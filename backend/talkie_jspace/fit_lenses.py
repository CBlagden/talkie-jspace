"""Fit fresh Jacobian lenses for every Talkie model on one shared corpus."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from .artifacts import PRODUCER, sha256_file, validate_lens_artifact, write_json_atomic
from .manifest import MODEL_SPECS, ModelSpec, get_model_spec
from .provenance import (
    CORPUS_CONFIG,
    CORPUS_COUNT,
    CORPUS_LICENSE_NOTE,
    CORPUS_MIN_CHARS,
    CORPUS_PROMPT_SHA256,
    CORPUS_REPO,
    CORPUS_REVISION,
    CORPUS_SELECTION,
    CORPUS_SPLIT,
    FIT_DIM_BATCH,
    FIT_MAX_SEQ_LEN,
    JLENS_REVISION,
)
from .talkie_adapter import TalkieTransformersLensModel

# Use a generic pretraining-like corpus, following the upstream JLens fitting
# guidance.  This deliberately does not read from any published Talkie lens
# repository, so both the corpus selection and every matrix are independent of
# the existing Talkie J-spaces.
def _prompt_digest(prompts: list[str]) -> str:
    canonical = json.dumps(prompts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_fit_prompts(cache_dir: str | None = None) -> tuple[list[str], dict]:
    """Stream the pinned WikiText records selected by upstream's example rule."""

    from datasets import load_dataset

    dataset = load_dataset(
        CORPUS_REPO,
        CORPUS_CONFIG,
        split=CORPUS_SPLIT,
        revision=CORPUS_REVISION,
        streaming=True,
        cache_dir=cache_dir,
    )
    prompts: list[str] = []
    for record in dataset:
        text = record.get("text")
        if isinstance(text, str) and len(text.strip()) >= CORPUS_MIN_CHARS:
            prompts.append(text)
            if len(prompts) == CORPUS_COUNT:
                break
    if len(prompts) != CORPUS_COUNT:
        raise ValueError(
            f"Pinned corpus yielded {len(prompts)} usable records, expected {CORPUS_COUNT}"
        )
    prompt_sha256 = _prompt_digest(prompts)
    if prompt_sha256 != CORPUS_PROMPT_SHA256:
        raise ValueError(
            "Pinned corpus prompt digest changed; refusing to fit non-canonical prompts"
        )
    return prompts, {
        "repo": CORPUS_REPO,
        "revision": CORPUS_REVISION,
        "config": CORPUS_CONFIG,
        "split": CORPUS_SPLIT,
        "count": len(prompts),
        "sha256": prompt_sha256,
        "selection": CORPUS_SELECTION,
        "license": CORPUS_LICENSE_NOTE,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--model",
        choices=["all", *MODEL_SPECS],
        default="all",
        help="Fit all three models sequentially, or one named model.",
    )
    result.add_argument(
        "--output-root",
        default=os.environ.get("TALKIE_LENS_ROOT", "/runpod-volume/lenses"),
        help="Root containing <model-id>/lens.pt and manifest.json.",
    )
    result.add_argument(
        "--cache-dir",
        default=os.environ.get(
            "TALKIE_HF_HOME",
            os.environ.get("HF_HOME", "/runpod-volume/.cache/huggingface"),
        ),
    )
    result.add_argument(
        "--dim-batch",
        type=int,
        default=FIT_DIM_BATCH,
        help="Rows per backward pass. The canonical 56-row profile fits the full graph on 96 GB.",
    )
    result.add_argument("--max-seq-len", type=int, default=FIT_MAX_SEQ_LEN)
    result.add_argument("--checkpoint-every", type=int, default=8)
    result.add_argument("--no-resume", action="store_true")
    result.add_argument(
        "--force",
        action="store_true",
        help="Replace a completed, verified lens instead of safely skipping it.",
    )
    return result


def _save_lens_atomic(lens, path: Path, torch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    lens.save(str(temporary), dtype=torch.float16)
    os.replace(temporary, path)


def _manifest(
    *,
    spec: ModelSpec,
    lens_path: Path,
    lens,
    corpus: dict,
    dim_batch: int,
    max_seq_len: int,
    elapsed: float,
    torch,
) -> dict:
    return {
        "schema_version": 1,
        "producer": PRODUCER,
        "created_utc": datetime.now(UTC).isoformat(),
        "model_id": spec.model_id,
        "model_repo": spec.inference_repo,
        "model_revision": spec.inference_revision,
        "official_model_repo": spec.official_repo,
        "official_model_revision": spec.official_revision,
        "source_layers": list(spec.source_layers),
        "target_layer": spec.target_layer,
        "d_model": spec.d_model,
        "n_layers": spec.n_layers,
        "artifact": {
            "filename": lens_path.name,
            "sha256": sha256_file(lens_path),
            "size_bytes": lens_path.stat().st_size,
            "storage_dtype": "torch.float16",
            "format": "jlens.JacobianLens",
        },
        "fit": {
            "n_prompts": lens.n_prompts,
            "max_seq_len": max_seq_len,
            "dim_batch": dim_batch,
            "elapsed_seconds": elapsed,
            "gpu": torch.cuda.get_device_name(0),
        },
        "corpus": {
            "repo": corpus["repo"],
            "revision": corpus["revision"],
            "config": corpus.get("config"),
            "split": corpus.get("split"),
            "selection": corpus.get("selection"),
            "license": corpus.get("license"),
            "prompt_sha256": corpus.get("sha256"),
            "declared_count": corpus.get("count"),
        },
        "software": {
            "jlens_revision": JLENS_REVISION,
            "torch_version": torch.__version__,
            "backend": PRODUCER,
        },
    }


def _load_model(spec: ModelSpec, cache_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_files_only = os.environ.get("TALKIE_LOCAL_FILES_ONLY", "").lower() in {
        "1",
        "true",
        "yes",
    }
    tokenizer = AutoTokenizer.from_pretrained(
        spec.inference_repo,
        revision=spec.inference_revision,
        trust_remote_code=True,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    causal_lm = AutoModelForCausalLM.from_pretrained(
        spec.inference_repo,
        revision=spec.inference_revision,
        code_revision=spec.inference_revision,
        trust_remote_code=True,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    return causal_lm, tokenizer, TalkieTransformersLensModel(causal_lm, tokenizer)


def _checkpoint_provenance(
    *, spec: ModelSpec, corpus: dict, dim_batch: int, max_seq_len: int
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "model_id": spec.model_id,
        "model_repo": spec.inference_repo,
        "model_revision": spec.inference_revision,
        "source_layers": list(spec.source_layers),
        "target_layer": spec.target_layer,
        "d_model": spec.d_model,
        "corpus_repo": corpus["repo"],
        "corpus_revision": corpus["revision"],
        "corpus_prompt_sha256": corpus["sha256"],
        "corpus_count": corpus["count"],
        "dim_batch": dim_batch,
        "max_seq_len": max_seq_len,
        "jlens_revision": JLENS_REVISION,
    }


def _prepare_checkpoint(
    *, checkpoint_path: Path, provenance_path: Path, expected: dict, resume: bool
) -> None:
    if not resume:
        checkpoint_path.unlink(missing_ok=True)
        provenance_path.unlink(missing_ok=True)
    if checkpoint_path.exists():
        if not provenance_path.is_file():
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no provenance sidecar; refuse unsafe resume"
            )
        try:
            observed = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid checkpoint provenance at {provenance_path}: {exc}") from exc
        if observed != expected:
            raise ValueError(
                f"Checkpoint provenance mismatch at {provenance_path}; pass --no-resume"
            )
    else:
        write_json_atomic(provenance_path, expected)


def fit_one(
    *,
    spec: ModelSpec,
    prompts: list[str],
    corpus: dict,
    output_root: Path,
    cache_dir: str,
    dim_batch: int,
    max_seq_len: int,
    checkpoint_every: int,
    resume: bool,
    force: bool,
) -> dict:
    import torch
    from jlens import fit

    model_dir = output_root / spec.model_id
    lens_path = model_dir / "lens.pt"
    manifest_path = model_dir / "manifest.json"
    checkpoint_path = model_dir / "fit.checkpoint.pt"
    checkpoint_provenance_path = model_dir / "fit.checkpoint.json"
    model_dir.mkdir(parents=True, exist_ok=True)

    if lens_path.exists() and not force:
        try:
            manifest = validate_lens_artifact(spec, lens_path)
        except (FileNotFoundError, ValueError):
            # ``jlens.fit`` writes a final checkpoint before we atomically save
            # lens.pt and then its manifest. A process interruption between
            # those two final writes can therefore leave an invalid release
            # artifact beside a perfectly usable checkpoint. Only continue
            # past the invalid artifact when a resumable checkpoint exists;
            # _prepare_checkpoint below will still require its exact sidecar
            # provenance before loading it.
            if not (resume and checkpoint_path.is_file()):
                raise
            logging.warning(
                "%s has an incomplete final artifact; recovering from its checkpoint",
                spec.model_id,
            )
        else:
            # A crash after the manifest commit but before checkpoint cleanup
            # is harmless. Reclaim the multi-gigabyte checkpoint on retry.
            checkpoint_path.unlink(missing_ok=True)
            checkpoint_provenance_path.unlink(missing_ok=True)
            logging.info("%s already has a verified fresh lens; skipping", spec.model_id)
            return manifest

    effective_resume = resume and not force
    _prepare_checkpoint(
        checkpoint_path=checkpoint_path,
        provenance_path=checkpoint_provenance_path,
        expected=_checkpoint_provenance(
            spec=spec,
            corpus=corpus,
            dim_batch=dim_batch,
            max_seq_len=max_seq_len,
        ),
        resume=effective_resume,
    )

    logging.info("loading %s from %s", spec.model_id, spec.inference_repo)
    causal_lm = tokenizer = adapter = None
    try:
        causal_lm, tokenizer, adapter = _load_model(spec, cache_dir)
        started = time.perf_counter()
        lens = fit(
            adapter,
            prompts,
            source_layers=spec.source_layers,
            target_layer=spec.target_layer,
            dim_batch=dim_batch,
            max_seq_len=max_seq_len,
            checkpoint_path=str(checkpoint_path),
            checkpoint_every=checkpoint_every,
            resume=effective_resume,
        )
        elapsed = time.perf_counter() - started
        _save_lens_atomic(lens, lens_path, torch)
        manifest = _manifest(
            spec=spec,
            lens_path=lens_path,
            lens=lens,
            corpus=corpus,
            dim_batch=dim_batch,
            max_seq_len=max_seq_len,
            elapsed=elapsed,
            torch=torch,
        )
        write_json_atomic(manifest_path, manifest)
        validate_lens_artifact(spec, lens_path)
        checkpoint_path.unlink(missing_ok=True)
        checkpoint_provenance_path.unlink(missing_ok=True)
        logging.info("saved and verified %s (%s)", lens_path, manifest["artifact"]["sha256"])
        return manifest
    finally:
        del adapter, tokenizer, causal_lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _write_aggregate(output_root: Path) -> None:
    manifests: dict[str, dict] = {}
    for model_id, spec in MODEL_SPECS.items():
        lens_path = output_root / model_id / "lens.pt"
        if lens_path.is_file():
            manifests[model_id] = validate_lens_artifact(spec, lens_path)
    artifacts = {
        model_id: {
            "manifest": f"{model_id}/manifest.json",
            "lens": f"{model_id}/lens.pt",
            "sha256": manifest["artifact"]["sha256"],
            "size_bytes": manifest["artifact"]["size_bytes"],
            "model_revision": manifest["model_revision"],
        }
        for model_id, manifest in manifests.items()
    }
    write_json_atomic(
        output_root / "manifest.json",
        {
            "schema_version": 1,
            "producer": PRODUCER,
            "updated_utc": datetime.now(UTC).isoformat(),
            "artifacts": artifacts,
        },
    )


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dim_batch < 1:
        raise ValueError("--dim-batch must be positive")
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Fitting 13B lenses requires a CUDA GPU")

    prompts, corpus = load_fit_prompts(args.cache_dir)
    selected = list(MODEL_SPECS) if args.model == "all" else [args.model]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    manifests: dict[str, dict] = {}
    for model_id in selected:
        spec = get_model_spec(model_id)
        manifests[model_id] = fit_one(
            spec=spec,
            prompts=prompts,
            corpus=corpus,
            output_root=output_root,
            cache_dir=args.cache_dir,
            dim_batch=args.dim_batch,
            max_seq_len=args.max_seq_len,
            checkpoint_every=args.checkpoint_every,
            resume=not args.no_resume,
            force=args.force,
        )
        _write_aggregate(output_root)

    logging.info("all requested lenses are complete: %s", ", ".join(manifests))


if __name__ == "__main__":
    main()
