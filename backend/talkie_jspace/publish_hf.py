"""Publish the three verified, freshly fitted J-space artifacts to Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import validate_lens_artifact
from .manifest import MODEL_SPECS, ModelSpec, get_model_spec

DEFAULT_NAMESPACE = "agamemnon"
UPLOAD_FILENAMES = (
    "README.md",
    "manifest.json",
    "THIRD_PARTY_NOTICES.md",
    "lens.pt",
)
UPLOAD_COMMIT_MESSAGE = "Publish freshly fitted Talkie J-space"
UPLOAD_COMMIT_DESCRIPTION = (
    "Atomically upload the verified model card, provenance manifest, third-party notices, "
    "and Jacobian-lens matrix."
)
_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True, slots=True)
class PublicationPlan:
    model_id: str
    repo_id: str
    model_dir: Path
    card: str
    third_party_notice: str
    commands: tuple[tuple[str, ...], ...]

    def dry_run_dict(self) -> dict[str, Any]:
        return {
            "modelId": self.model_id,
            "repoId": self.repo_id,
            "files": list(UPLOAD_FILENAMES),
            "commands": [shlex.join(command) for command in self.commands],
        }


def repository_name(spec: ModelSpec) -> str:
    return f"{spec.model_id}-jspace"


def repository_id(namespace: str, spec: ModelSpec) -> str:
    if not _NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(
            "namespace may contain only letters, numbers, underscore, dot, and hyphen"
        )
    return f"{namespace}/{repository_name(spec)}"


def render_model_card(spec: ModelSpec, manifest: dict[str, Any], repo_id: str) -> str:
    artifact = manifest["artifact"]
    fit = manifest["fit"]
    corpus = manifest["corpus"]
    software = manifest["software"]
    layers = manifest["source_layers"]
    layer_text = f"{layers[0]}–{layers[-1]}" if layers else "none"
    matrix_count = len(layers)
    matrix_shape = f"{manifest['d_model']} × {manifest['d_model']}"
    return f"""---
license: apache-2.0
library_name: jlens
datasets:
- {corpus['repo']}
tags:
- jacobian-lens
- jspace
- mechanistic-interpretability
- talkie
- pytorch
---

# {spec.display_name} J-Space

This repository contains a Jacobian-lens J-space matrix for
[`{spec.inference_repo}`](https://huggingface.co/{spec.inference_repo}).

## Freshly fit by this project

**This matrix was freshly fit by the Talkie J-Space project.** It was computed from the pinned
Talkie checkpoint and shared prompt corpus recorded in `manifest.json`. It was not copied,
converted, averaged, or downloaded from any pre-existing Talkie J-space or Jacobian-lens artifact.

The repository intentionally contains no Talkie model weights and no fitting checkpoint.

## Matrix and fit

| Field | Value |
|---|---|
| Model | `{spec.inference_repo}` |
| Model revision | `{manifest['model_revision']}` |
| Source layers | {layer_text} |
| Target layer | {manifest['target_layer']} |
| Residual width | {manifest['d_model']} |
| Prompts completed | {fit['n_prompts']} |
| Maximum prompt length | {fit['max_seq_len']} tokens |
| Dimension batch | {fit['dim_batch']} |
| GPU | {fit['gpu']} |
| Corpus | `{corpus['repo']}` |
| Corpus revision | `{corpus['revision']}` |
| Jacobian Lens revision | `{software['jlens_revision']}` |
| Artifact SHA-256 | `{artifact['sha256']}` |
| Artifact bytes | {artifact['size_bytes']} |

The artifact has {matrix_count} fp16 matrices of shape {matrix_shape}, mapping residual states from
layers {layer_text} into the layer-{manifest['target_layer']} basis. `manifest.json` is the
machine-readable source of truth for exact provenance and checksum verification.

## Loading

```python
from jlens import JacobianLens

lens = JacobianLens.from_pretrained("{repo_id}")
print(lens.source_layers, lens.d_model)
```

Use the exact model revision in `manifest.json` with the Talkie adapter from the Talkie J-Space
backend. A Jacobian lens is architecture- and revision-specific.

## Limitations

This is an interpretability research artifact, not a factuality or safety classifier. J-space
readouts can be misleading and should be validated against model behavior. {spec.content_warning}

## License and attribution

The matrix and project-authored metadata are released under Apache-2.0. Upstream Apache-2.0, MIT,
CC-BY-SA, and GFDL attributions are in `THIRD_PARTY_NOTICES.md`. The underlying model remains
subject to its own model card and license.
"""


def build_commands(
    *,
    repo_id: str,
    model_dir: Path,
    private: bool = False,
) -> tuple[tuple[str, ...], ...]:
    create = ["hf", "repos", "create", repo_id, "--type", "model", "--exist-ok"]
    if private:
        create.append("--private")

    upload = [
        "hf",
        "upload",
        repo_id,
        str(model_dir),
        ".",
        "--type",
        "model",
    ]
    for filename in UPLOAD_FILENAMES:
        upload.extend(("--include", filename))
    upload.extend(
        (
            "--commit-message",
            UPLOAD_COMMIT_MESSAGE,
            "--commit-description",
            UPLOAD_COMMIT_DESCRIPTION,
        )
    )
    return (tuple(create), tuple(upload))


def third_party_notice_text() -> str:
    source = Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md"
    return source.read_text(encoding="utf-8")


def plan_model(
    *,
    spec: ModelSpec,
    lens_root: Path,
    namespace: str,
    private: bool = False,
) -> PublicationPlan:
    model_dir = lens_root / spec.model_id
    lens_path = model_dir / "lens.pt"
    manifest = validate_lens_artifact(spec, lens_path)
    repo_id = repository_id(namespace, spec)
    return PublicationPlan(
        model_id=spec.model_id,
        repo_id=repo_id,
        model_dir=model_dir,
        card=render_model_card(spec, manifest, repo_id),
        third_party_notice=third_party_notice_text(),
        commands=build_commands(repo_id=repo_id, model_dir=model_dir, private=private),
    )


def execute_plan(plan: PublicationPlan) -> None:
    if shutil.which("hf") is None:
        raise RuntimeError("The official `hf` CLI is required; install it before publishing")
    (plan.model_dir / "README.md").write_text(plan.card, encoding="utf-8")
    (plan.model_dir / "THIRD_PARTY_NOTICES.md").write_text(
        plan.third_party_notice, encoding="utf-8"
    )
    for command in plan.commands:
        subprocess.run(command, check=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--namespace",
        default=os.environ.get("HF_NAMESPACE", DEFAULT_NAMESPACE),
        help=f"Hugging Face namespace (default: HF_NAMESPACE or {DEFAULT_NAMESPACE}).",
    )
    result.add_argument(
        "--lens-root",
        default=os.environ.get("TALKIE_LENS_ROOT", "/runpod-volume/lenses"),
    )
    result.add_argument("--model", choices=["all", *MODEL_SPECS], default="all")
    result.add_argument("--private", action="store_true", help="Create private model repos.")
    result.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify artifacts and print exact hf commands without writing or uploading.",
    )
    return result


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    selected = list(MODEL_SPECS) if args.model == "all" else [args.model]
    plans = [
        plan_model(
            spec=get_model_spec(model_id),
            lens_root=Path(args.lens_root),
            namespace=args.namespace,
            private=args.private,
        )
        for model_id in selected
    ]
    if args.dry_run:
        print(json.dumps({"dryRun": True, "publications": [p.dry_run_dict() for p in plans]}, indent=2))
        return
    for plan in plans:
        execute_plan(plan)


if __name__ == "__main__":
    main()
