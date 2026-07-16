import os
import unittest
from unittest.mock import patch

from talkie_jspace.manifest import MODEL_SPECS, get_model_spec


class ManifestTests(unittest.TestCase):
    def test_contains_all_three_talkie_models(self):
        self.assertEqual(
            set(MODEL_SPECS),
            {
                "talkie-1930-13b-base",
                "talkie-1930-13b-it",
                "talkie-web-13b-base",
            },
        )
        for spec in MODEL_SPECS.values():
            self.assertEqual(spec.source_layers, tuple(range(39)))
            self.assertEqual(spec.target_layer, 39)
            self.assertEqual(spec.n_layers, 40)
            self.assertTrue(all(layer < spec.target_layer for layer in spec.source_layers))
            self.assertEqual(spec.d_model, 5120)
            self.assertEqual(len(spec.inference_revision), 40)

    def test_repo_id_alias_resolves(self):
        spec = get_model_spec("talkie-lm/talkie-1930-13b-it")
        self.assertEqual(spec.model_id, "talkie-1930-13b-it")

    def test_it_lens_comes_from_environment(self):
        spec = MODEL_SPECS["talkie-1930-13b-it"]
        with patch.dict(
            os.environ, {"TALKIE_IT_LENS": "/volume/it/lens.pt"}, clear=True
        ):
            self.assertEqual(spec.resolve_lens(), "/volume/it/lens.pt")

    def test_every_lens_is_local_and_project_generated(self):
        with patch.dict(
            os.environ,
            {"TALKIE_LENS_ROOT": "/volume/lenses", "HF_NAMESPACE": "agamemnon"},
            clear=True,
        ):
            for spec in MODEL_SPECS.values():
                self.assertEqual(
                    spec.resolve_lens(), f"/volume/lenses/{spec.model_id}/lens.pt"
                )
                self.assertFalse(hasattr(spec, "lens_repo"))
                self.assertEqual(
                    spec.public_dict()["publication_target"],
                    f"agamemnon/{spec.model_id}-jspace",
                )


if __name__ == "__main__":
    unittest.main()
