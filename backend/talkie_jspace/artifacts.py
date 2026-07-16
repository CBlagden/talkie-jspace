"""Create and verify project-owned lens artifact manifests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .manifest import ModelSpec
from .provenance import (
    CORPUS_CONFIG,
    CORPUS_COUNT,
    CORPUS_LICENSE_NOTE,
    CORPUS_PROMPT_SHA256,
    CORPUS_REPO,
    CORPUS_REVISION,
    CORPUS_SELECTION,
    CORPUS_SPLIT,
    FIT_DIM_BATCH,
    FIT_MAX_SEQ_LEN,
    JLENS_REVISION,
)

PRODUCER = "talkie-jspace-backend"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def validate_lens_artifact(spec: ModelSpec, lens_path: str | Path) -> dict[str, Any]:
    """Verify provenance, checksum, and the serialized matrix contents.

    The manifest alone is not evidence that ``lens.pt`` is a usable Jacobian
    lens.  Publication and serving both call this function, so deserialize via
    PyTorch's restricted weights-only loader and validate every matrix before
    accepting an artifact.
    """

    path = Path(lens_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fresh lens for {spec.model_id} is missing at {path}; run talkie-fit-lenses."
        )
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Project manifest is missing beside {path}; refusing an unverified lens."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid lens manifest at {manifest_path}: {exc}") from exc

    expected = {
        "schema_version": 1,
        "producer": PRODUCER,
        "model_id": spec.model_id,
        "model_repo": spec.inference_repo,
        "model_revision": spec.inference_revision,
        "official_model_repo": spec.official_repo,
        "official_model_revision": spec.official_revision,
        "source_layers": list(spec.source_layers),
        "target_layer": spec.target_layer,
        "d_model": spec.d_model,
        "n_layers": spec.n_layers,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"Lens manifest mismatch for {key}: expected {value!r}, got {manifest.get(key)!r}"
            )

    artifact = manifest.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("Lens manifest is missing artifact metadata")
    if artifact.get("filename") != path.name:
        raise ValueError("Lens manifest filename does not match configured artifact")
    if artifact.get("storage_dtype") != "torch.float16":
        raise ValueError("Lens manifest storage dtype is not the release dtype")
    if artifact.get("format") != "jlens.JacobianLens":
        raise ValueError("Lens manifest format is not the JLens release format")
    size = path.stat().st_size
    if artifact.get("size_bytes") != size:
        raise ValueError("Lens artifact size does not match its manifest")
    digest = sha256_file(path)
    if artifact.get("sha256") != digest:
        raise ValueError("Lens artifact SHA-256 does not match its manifest")
    fit = manifest.get("fit")
    corpus = manifest.get("corpus")
    if not isinstance(fit, dict) or not isinstance(corpus, dict):
        raise ValueError("Lens manifest is missing fit or corpus provenance")
    expected_fit = {
        "n_prompts": CORPUS_COUNT,
        "max_seq_len": FIT_MAX_SEQ_LEN,
        "dim_batch": FIT_DIM_BATCH,
    }
    for key, value in expected_fit.items():
        if fit.get(key) != value:
            raise ValueError(
                f"Lens fit provenance mismatch for {key}: expected {value!r}, "
                f"got {fit.get(key)!r}"
            )
    expected_corpus = {
        "repo": CORPUS_REPO,
        "revision": CORPUS_REVISION,
        "config": CORPUS_CONFIG,
        "split": CORPUS_SPLIT,
        "selection": CORPUS_SELECTION,
        "license": CORPUS_LICENSE_NOTE,
        "prompt_sha256": CORPUS_PROMPT_SHA256,
        "declared_count": CORPUS_COUNT,
    }
    for key, value in expected_corpus.items():
        if corpus.get(key) != value:
            raise ValueError(
                f"Lens corpus provenance mismatch for {key}: expected {value!r}, "
                f"got {corpus.get(key)!r}"
            )
    software = manifest.get("software")
    if not isinstance(software, dict):
        raise ValueError("Lens manifest is missing software provenance")
    if software.get("jlens_revision") != JLENS_REVISION:
        raise ValueError("Lens manifest JLens revision does not match the pinned fitter")

    try:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Lens artifact cannot be deserialized safely: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("Lens artifact must contain a checkpoint dictionary")
    jacobians = checkpoint.get("J")
    if not isinstance(jacobians, dict):
        raise ValueError("Lens artifact is missing its Jacobian matrix dictionary")
    if checkpoint.get("d_model") != spec.d_model:
        raise ValueError("Lens artifact d_model does not match the model specification")
    if checkpoint.get("source_layers") != list(spec.source_layers):
        raise ValueError("Lens artifact source layers do not match the model specification")
    if checkpoint.get("n_prompts") != fit.get("n_prompts"):
        raise ValueError("Lens artifact prompt count does not match its manifest")
    if set(jacobians) != set(spec.source_layers):
        raise ValueError("Lens artifact matrix keys do not match its fitted source layers")

    expected_shape = (spec.d_model, spec.d_model)
    for layer in spec.source_layers:
        matrix = jacobians[layer]
        if not torch.is_tensor(matrix):
            raise ValueError(f"Lens matrix L{layer} is not a tensor")
        if tuple(matrix.shape) != expected_shape:
            raise ValueError(
                f"Lens matrix L{layer} has shape {tuple(matrix.shape)}, expected {expected_shape}"
            )
        if matrix.dtype != torch.float16:
            raise ValueError(
                f"Lens matrix L{layer} has dtype {matrix.dtype}, expected torch.float16"
            )
        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError(f"Lens matrix L{layer} contains NaN or infinite values")
    return manifest
