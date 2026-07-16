import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from talkie_jspace.artifacts import PRODUCER, sha256_file, validate_lens_artifact
from talkie_jspace.manifest import MODEL_SPECS
from talkie_jspace.provenance import (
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


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Finite:
    def __init__(self, value):
        self.value = value

    def all(self):
        return _Scalar(self.value)


class _Tensor:
    def __init__(self, shape=(4, 4), *, finite=True):
        self.shape = shape
        self.dtype = "float16"
        self.finite = finite


class ArtifactTests(unittest.TestCase):
    def _artifact(self):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        lens = root / "lens.pt"
        spec = replace(
            MODEL_SPECS["talkie-1930-13b-base"],
            source_layers=(1, 2),
            target_layer=3,
            d_model=4,
            n_layers=4,
        )
        lens.write_bytes(b"serialized-fresh-lens")
        checkpoint = {
            "J": {1: _Tensor(), 2: _Tensor()},
            "n_prompts": CORPUS_COUNT,
            "source_layers": [1, 2],
            "d_model": 4,
        }
        manifest = {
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
            "artifact": {
                "filename": "lens.pt",
                "size_bytes": lens.stat().st_size,
                "sha256": sha256_file(lens),
                "storage_dtype": "torch.float16",
                "format": "jlens.JacobianLens",
            },
            "fit": {
                "n_prompts": CORPUS_COUNT,
                "max_seq_len": FIT_MAX_SEQ_LEN,
                "dim_batch": FIT_DIM_BATCH,
            },
            "corpus": {
                "repo": CORPUS_REPO,
                "revision": CORPUS_REVISION,
                "config": CORPUS_CONFIG,
                "split": CORPUS_SPLIT,
                "selection": CORPUS_SELECTION,
                "license": CORPUS_LICENSE_NOTE,
                "prompt_sha256": CORPUS_PROMPT_SHA256,
                "declared_count": CORPUS_COUNT,
            },
            "software": {"jlens_revision": JLENS_REVISION},
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return temporary, lens, spec, checkpoint

    @staticmethod
    def _validate(spec, lens, checkpoint):
        fake_torch = SimpleNamespace(
            float16="float16",
            load=lambda *args, **kwargs: checkpoint,
            is_tensor=lambda value: isinstance(value, _Tensor),
            isfinite=lambda value: _Finite(value.finite),
        )
        with patch.dict(sys.modules, {"torch": fake_torch}):
            return validate_lens_artifact(spec, lens)

    def test_accepts_project_owned_checksum_matched_lens(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        manifest = self._validate(spec, lens, checkpoint)
        self.assertEqual(manifest["producer"], PRODUCER)

    def test_rejects_tampered_lens(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        lens.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "size|SHA-256"):
            self._validate(spec, lens, checkpoint)

    def test_rejects_incomplete_fit(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        path = lens.parent / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["fit"]["n_prompts"] = CORPUS_COUNT - 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "n_prompts"):
            self._validate(spec, lens, checkpoint)

    def test_rejects_tampered_corpus_provenance(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        path = lens.parent / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["corpus"]["prompt_sha256"] = "0" * 64
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "corpus provenance"):
            self._validate(spec, lens, checkpoint)

    def test_rejects_nonfinite_matrix(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        checkpoint["J"][1].finite = False
        with self.assertRaisesRegex(ValueError, "NaN|infinite"):
            self._validate(spec, lens, checkpoint)

    def test_rejects_wrong_matrix_shape(self):
        temporary, lens, spec, checkpoint = self._artifact()
        self.addCleanup(temporary.cleanup)
        checkpoint["J"][2].shape = (3, 3)
        with self.assertRaisesRegex(ValueError, "shape"):
            self._validate(spec, lens, checkpoint)


if __name__ == "__main__":
    unittest.main()
