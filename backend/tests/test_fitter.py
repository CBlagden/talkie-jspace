import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from talkie_jspace.fit_lenses import (
    _checkpoint_provenance,
    _prepare_checkpoint,
    fit_one,
    parser,
)
from talkie_jspace.manifest import MODEL_SPECS
from talkie_jspace.preflight import parser as preflight_parser
from talkie_jspace.provenance import FIT_DIM_BATCH, FIT_MAX_SEQ_LEN


class FitterTests(unittest.TestCase):
    def test_default_job_fits_all_models(self):
        args = parser().parse_args([])
        self.assertEqual(args.model, "all")
        self.assertEqual(args.dim_batch, FIT_DIM_BATCH)
        self.assertFalse(args.force)
        self.assertFalse(args.no_resume)

    def test_preflight_defaults_to_canonical_full_layer_fit(self):
        args = preflight_parser().parse_args([])
        spec = MODEL_SPECS[args.model]
        self.assertEqual(spec.source_layers, tuple(range(spec.target_layer)))
        self.assertEqual(args.dim_batch, FIT_DIM_BATCH)
        self.assertEqual(args.max_seq_len, FIT_MAX_SEQ_LEN)

    def test_checkpoint_resume_requires_matching_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "fit.checkpoint.pt"
            provenance = root / "fit.checkpoint.json"
            checkpoint.write_bytes(b"checkpoint")
            provenance.write_text(json.dumps({"model": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                _prepare_checkpoint(
                    checkpoint_path=checkpoint,
                    provenance_path=provenance,
                    expected={"model": "right"},
                    resume=True,
                )

    def test_checkpoint_provenance_pins_dim_batch(self):
        spec = MODEL_SPECS["talkie-1930-13b-base"]
        provenance = _checkpoint_provenance(
            spec=spec,
            corpus={
                "repo": "corpus/repo",
                "revision": "corpus-revision",
                "sha256": "prompt-digest",
                "count": 128,
            },
            dim_batch=64,
            max_seq_len=128,
        )
        self.assertEqual(provenance["dim_batch"], 64)

    def test_no_resume_discards_stale_checkpoint_and_writes_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "fit.checkpoint.pt"
            provenance = root / "fit.checkpoint.json"
            checkpoint.write_bytes(b"stale")
            provenance.write_text("{}", encoding="utf-8")
            expected = {"model": "fresh"}
            _prepare_checkpoint(
                checkpoint_path=checkpoint,
                provenance_path=provenance,
                expected=expected,
                resume=False,
            )
            self.assertFalse(checkpoint.exists())
            self.assertEqual(json.loads(provenance.read_text(encoding="utf-8")), expected)

    def test_incomplete_final_artifact_resumes_from_matching_checkpoint(self):
        class FakeLens:
            n_prompts = 128

            @staticmethod
            def save(path, *, dtype):
                Path(path).write_bytes(b"complete lens")

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            spec = MODEL_SPECS["talkie-1930-13b-base"]
            model_dir = output_root / spec.model_id
            model_dir.mkdir()
            lens_path = model_dir / "lens.pt"
            checkpoint = model_dir / "fit.checkpoint.pt"
            provenance = model_dir / "fit.checkpoint.json"
            lens_path.write_bytes(b"interrupted final save")
            checkpoint.write_bytes(b"valid checkpoint")
            corpus = {
                "repo": "corpus/repo",
                "revision": "corpus-revision",
                "sha256": "prompt-digest",
                "count": 128,
            }
            provenance.write_text(
                json.dumps(
                    _checkpoint_provenance(
                        spec=spec,
                        corpus=corpus,
                        dim_batch=64,
                        max_seq_len=128,
                    )
                ),
                encoding="utf-8",
            )

            fake_torch = ModuleType("torch")
            fake_torch.float16 = "float16"
            fake_torch.__version__ = "test"
            fake_torch.cuda = SimpleNamespace(
                get_device_name=lambda index: "test GPU",
                is_available=lambda: False,
            )
            fake_jlens = ModuleType("jlens")
            fit_calls = []

            def fake_fit(*args, **kwargs):
                fit_calls.append(kwargs)
                return FakeLens()

            fake_jlens.fit = fake_fit
            with (
                patch.dict(sys.modules, {"torch": fake_torch, "jlens": fake_jlens}),
                patch(
                    "talkie_jspace.fit_lenses._load_model",
                    return_value=(object(), object(), object()),
                ),
                patch(
                    "talkie_jspace.fit_lenses.validate_lens_artifact",
                    side_effect=[ValueError("incomplete"), {"ok": True}],
                ),
            ):
                manifest = fit_one(
                    spec=spec,
                    prompts=["prompt"],
                    corpus=corpus,
                    output_root=output_root,
                    cache_dir=directory,
                    dim_batch=64,
                    max_seq_len=128,
                    checkpoint_every=8,
                    resume=True,
                    force=False,
                )

            self.assertTrue(manifest["artifact"]["sha256"])
            self.assertTrue(fit_calls[0]["resume"])
            self.assertFalse(checkpoint.exists())
            self.assertFalse(provenance.exists())


if __name__ == "__main__":
    unittest.main()
