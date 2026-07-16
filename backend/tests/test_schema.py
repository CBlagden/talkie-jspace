import unittest

from talkie_jspace.schema import RequestError, parse_analyze_request


class SchemaTests(unittest.TestCase):
    def test_defaults_match_frontend_contract(self):
        request, spec = parse_analyze_request(
            {"modelId": "talkie-1930-13b-base", "prompt": "The sea was"}
        )
        self.assertEqual(request.model_id, spec.model_id)
        self.assertEqual(request.mode, "jacobian")
        self.assertEqual(request.source_layers, tuple(range(39)))
        self.assertEqual(request.top_k, 5)
        self.assertEqual(request.max_new_tokens, 24)
        self.assertTrue(request.filter_non_word_tokens)

    def test_layers_are_deduplicated_and_sorted(self):
        request, _ = parse_analyze_request(
            {
                "modelId": "talkie-web-13b-base",
                "prompt": "A browser",
                "sourceLayers": [38, 0, 0],
                "topK": 3,
                "maxNewTokens": 0,
                "mode": "diff",
            }
        )
        self.assertEqual(request.source_layers, (0, 38))

    def test_rejects_target_layer_as_a_source(self):
        with self.assertRaisesRegex(RequestError, "unavailable"):
            parse_analyze_request(
                {
                    "modelId": "talkie-1930-13b-base",
                    "prompt": "x",
                    "sourceLayers": [39],
                }
            )

    def test_rejects_bool_where_integer_is_required(self):
        with self.assertRaisesRegex(RequestError, "topK must be an integer"):
            parse_analyze_request(
                {"modelId": "talkie-1930-13b-base", "prompt": "x", "topK": True}
            )

    def test_non_word_filter_is_explicit_and_type_checked(self):
        request, _ = parse_analyze_request(
            {
                "modelId": "talkie-1930-13b-base",
                "prompt": "x",
                "filterNonWordTokens": False,
            }
        )
        self.assertFalse(request.filter_non_word_tokens)
        with self.assertRaisesRegex(RequestError, "filterNonWordTokens must be a boolean"):
            parse_analyze_request(
                {
                    "modelId": "talkie-1930-13b-base",
                    "prompt": "x",
                    "filterNonWordTokens": 1,
                }
            )


if __name__ == "__main__":
    unittest.main()
