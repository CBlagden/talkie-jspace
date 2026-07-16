import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from talkie_jspace.artifacts import PRODUCER, sha256_file
from talkie_jspace.manifest import MODEL_SPECS
from talkie_jspace.publish_hf import (
    UPLOAD_COMMIT_DESCRIPTION,
    UPLOAD_COMMIT_MESSAGE,
    UPLOAD_FILENAMES,
    build_commands,
    main,
    plan_model,
    render_model_card,
    repository_id,
)


def write_artifact(root: Path, model_id: str):
    spec = MODEL_SPECS[model_id]
    model_dir = root / model_id
    model_dir.mkdir(parents=True)
    lens = model_dir / "lens.pt"
    lens.write_bytes(f"fresh-{model_id}".encode())
    manifest = {
        "schema_version": 1,
        "producer": PRODUCER,
        "model_id": spec.model_id,
        "model_repo": spec.inference_repo,
        "model_revision": spec.inference_revision,
        "source_layers": list(spec.source_layers),
        "target_layer": spec.target_layer,
        "d_model": spec.d_model,
        "artifact": {
            "filename": "lens.pt",
            "size_bytes": lens.stat().st_size,
            "sha256": sha256_file(lens),
        },
        "fit": {
            "n_prompts": 233,
            "max_seq_len": 128,
            "dim_batch": 64,
            "gpu": "Offline Test GPU",
        },
        "corpus": {
            "repo": "example/shared-corpus",
            "revision": "c" * 40,
            "declared_count": 233,
        },
        "software": {"jlens_revision": "j" * 40},
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return spec, manifest


def read_test_manifest(spec, lens_path):
    return json.loads((Path(lens_path).parent / "manifest.json").read_text(encoding="utf-8"))


class PublishHfTests(unittest.TestCase):
    def test_target_repo_names(self):
        expected = {
            "talkie-1930-13b-base": "agamemnon/talkie-1930-13b-base-jspace",
            "talkie-1930-13b-it": "agamemnon/talkie-1930-13b-it-jspace",
            "talkie-web-13b-base": "agamemnon/talkie-web-13b-base-jspace",
        }
        self.assertEqual(
            {model_id: repository_id("agamemnon", spec) for model_id, spec in MODEL_SPECS.items()},
            expected,
        )

    def test_model_card_declares_license_freshness_and_checksum(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec, manifest = write_artifact(Path(temporary), "talkie-1930-13b-base")
            repo_id = repository_id("agamemnon", spec)
            card = render_model_card(spec, manifest, repo_id)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("freshly fit by the Talkie J-Space project", card)
        self.assertIn("not copied", card)
        self.assertIn(manifest["artifact"]["sha256"], card)
        self.assertIn(repo_id, card)
        self.assertIn("contains no Talkie model weights", card)
        self.assertIn("39 fp16 matrices of shape 5120 × 5120", card)
        self.assertIn("layers 0–38 into the layer-39 basis", card)
        self.assertNotIn("base_model:", card)
        self.assertNotIn("fit.checkpoint.pt", card)

    def test_commands_upload_exact_allowlist(self):
        model_dir = Path("/runpod-volume/lenses/talkie-1930-13b-it")
        repo_id = "agamemnon/talkie-1930-13b-it-jspace"
        commands = build_commands(repo_id=repo_id, model_dir=model_dir)
        self.assertEqual(
            commands[0],
            ("hf", "repos", "create", repo_id, "--type", "model", "--exist-ok"),
        )
        self.assertEqual(len(commands), 2)
        upload = commands[1]
        self.assertEqual(
            upload[:7],
            (
                "hf",
                "upload",
                repo_id,
                str(model_dir),
                ".",
                "--type",
                "model",
            ),
        )
        included = tuple(
            upload[index + 1]
            for index, part in enumerate(upload)
            if part == "--include"
        )
        self.assertEqual(included, UPLOAD_FILENAMES)
        self.assertEqual(upload.count("--commit-message"), 1)
        self.assertEqual(upload[upload.index("--commit-message") + 1], UPLOAD_COMMIT_MESSAGE)
        self.assertEqual(upload.count("--commit-description"), 1)
        self.assertEqual(
            upload[upload.index("--commit-description") + 1],
            UPLOAD_COMMIT_DESCRIPTION,
        )
        flattened = " ".join(part for command in commands for part in command)
        self.assertNotIn("checkpoint", flattened)
        self.assertNotIn("safetensors", flattened)

    def test_private_only_changes_repository_creation(self):
        model_dir = Path("/runpod-volume/lenses/talkie-web-13b-base")
        repo_id = "agamemnon/talkie-web-13b-base-jspace"
        public = build_commands(repo_id=repo_id, model_dir=model_dir)
        private = build_commands(repo_id=repo_id, model_dir=model_dir, private=True)
        self.assertEqual(private[0], (*public[0], "--private"))
        self.assertEqual(private[1], public[1])

    def test_dry_run_verifies_all_models_without_writing_cards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for model_id in MODEL_SPECS:
                write_artifact(root, model_id)
            output = io.StringIO()
            with (
                patch(
                    "talkie_jspace.publish_hf.validate_lens_artifact",
                    side_effect=read_test_manifest,
                ),
                redirect_stdout(output),
            ):
                main(
                    [
                        "--namespace",
                        "agamemnon",
                        "--lens-root",
                        str(root),
                        "--model",
                        "all",
                        "--dry-run",
                    ]
                )
            payload = json.loads(output.getvalue())
            self.assertTrue(payload["dryRun"])
            self.assertEqual(len(payload["publications"]), 3)
            self.assertFalse(any(root.glob("*/README.md")))
            self.assertFalse(any(root.glob("*/THIRD_PARTY_NOTICES.md")))

    def test_plan_verifies_artifact_before_building_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec, _ = write_artifact(root, "talkie-web-13b-base")
            with patch(
                "talkie_jspace.publish_hf.validate_lens_artifact",
                side_effect=read_test_manifest,
            ):
                plan = plan_model(spec=spec, lens_root=root, namespace="agamemnon")
            self.assertEqual(plan.repo_id, "agamemnon/talkie-web-13b-base-jspace")
            self.assertEqual(plan.dry_run_dict()["files"], list(UPLOAD_FILENAMES))


if __name__ == "__main__":
    unittest.main()
