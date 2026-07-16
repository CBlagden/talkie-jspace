"""Run a real Talkie full-source-layer smoke test before a paid fit."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .artifacts import write_json_atomic
from .fit_lenses import _load_model
from .manifest import MODEL_SPECS, get_model_spec
from .provenance import FIT_DIM_BATCH, FIT_MAX_SEQ_LEN

SMOKE_PROMPT = (
    "A careful experiment begins by stating the question, recording the initial conditions, "
    "and separating observations from interpretation. Repeating the measurement under the same "
    "conditions helps reveal whether an apparent pattern is stable or accidental. Researchers "
    "then compare alternative explanations, preserve enough detail for another person to repeat "
    "the procedure, and report uncertainty alongside the result. "
) * 8


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--model",
        choices=list(MODEL_SPECS),
        default="talkie-1930-13b-base",
    )
    result.add_argument(
        "--cache-dir",
        default=os.environ.get(
            "TALKIE_HF_HOME",
            os.environ.get("HF_HOME", "/runpod-volume/.cache/huggingface"),
        ),
    )
    result.add_argument("--dim-batch", type=int, default=FIT_DIM_BATCH)
    result.add_argument("--max-seq-len", type=int, default=FIT_MAX_SEQ_LEN)
    result.add_argument(
        "--report",
        default=os.environ.get(
            "TALKIE_PREFLIGHT_REPORT", "/runpod-volume/talkie-jspace-preflight.json"
        ),
    )
    return result


def _reference_logits(causal_lm, input_ids):
    try:
        output = causal_lm(input_ids, use_cache=False)
    except TypeError:
        output = causal_lm(input_ids)
    return output.logits if hasattr(output, "logits") else output[0]


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dim_batch < 1:
        raise ValueError("--dim-batch must be positive")

    import torch
    import transformers
    from jlens.fitting import jacobian_for_prompt

    if not torch.cuda.is_available():
        raise RuntimeError("Preflight requires the same CUDA GPU intended for the paid fit")

    spec = get_model_spec(args.model)
    volume = Path(args.report).parent
    disk_before = shutil.disk_usage(volume)
    causal_lm = tokenizer = adapter = None
    try:
        logging.info("loading pinned preflight model %s", spec.inference_repo)
        causal_lm, tokenizer, adapter = _load_model(spec, args.cache_dir)
        input_ids = adapter.encode(SMOKE_PROMPT, max_length=args.max_seq_len)

        with torch.inference_mode():
            reference = _reference_logits(causal_lm, input_ids).float()
            adapted = adapter.unembed(adapter.forward(input_ids)).float()
        if reference.shape != adapted.shape:
            raise ValueError(
                f"adapter logits shape {tuple(adapted.shape)} != model {tuple(reference.shape)}"
            )
        difference = (reference - adapted).abs()
        max_abs_logit_error = float(difference.max().item())
        mean_abs_logit_error = float(difference.mean().item())
        torch.testing.assert_close(adapted, reference, rtol=0.02, atol=0.02)
        del reference, adapted, difference

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        logging.info(
            "running one full-size, %d-source-layer Jacobian prompt at dim_batch=%d",
            len(spec.source_layers),
            args.dim_batch,
        )
        jacobians, seq_len, valid_positions = jacobian_for_prompt(
            adapter,
            SMOKE_PROMPT,
            source_layers=spec.source_layers,
            target_layer=spec.target_layer,
            dim_batch=args.dim_batch,
            max_seq_len=args.max_seq_len,
        )
        expected_shape = (spec.d_model, spec.d_model)
        if set(jacobians) != set(spec.source_layers):
            raise ValueError("preflight returned the wrong Jacobian layer keys")
        for layer, matrix in jacobians.items():
            if tuple(matrix.shape) != expected_shape:
                raise ValueError(
                    f"preflight L{layer} shape {tuple(matrix.shape)} != {expected_shape}"
                )
            if not bool(torch.isfinite(matrix).all().item()):
                raise ValueError(f"preflight L{layer} contains NaN or infinite values")

        peak_vram = int(torch.cuda.max_memory_allocated())
        del jacobians
        gc.collect()
        torch.cuda.empty_cache()
        disk_after = shutil.disk_usage(volume)
        report = {
            "schema_version": 1,
            "completed_utc": datetime.now(UTC).isoformat(),
            "ok": True,
            "model_id": spec.model_id,
            "model_repo": spec.inference_repo,
            "model_revision": spec.inference_revision,
            "source_layers": list(spec.source_layers),
            "source_layer_count": len(spec.source_layers),
            "target_layer": spec.target_layer,
            "d_model": spec.d_model,
            "dim_batch": args.dim_batch,
            "max_seq_len": args.max_seq_len,
            "observed_seq_len": seq_len,
            "valid_positions": valid_positions,
            "max_abs_logit_error": max_abs_logit_error,
            "mean_abs_logit_error": mean_abs_logit_error,
            "gpu": torch.cuda.get_device_name(0),
            "peak_vram_bytes": peak_vram,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "volume_total_bytes": disk_after.total,
            "volume_free_bytes_before": disk_before.free,
            "volume_free_bytes_after": disk_after.free,
        }
        write_json_atomic(args.report, report)
        logging.info("preflight passed; report written to %s", args.report)
    finally:
        del adapter, tokenizer, causal_lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
