import unittest

from talkie_jspace.worker import WorkerService, handler


class FakeRuntime:
    def __init__(self):
        self.requests = []

    def health(self):
        return {"ok": True, "loadedModelId": None, "cuda": True, "gpu": "fake"}

    def analyze(self, request):
        self.requests.append(request)
        return {
            "modelId": request.model_id,
            "prompt": request.prompt,
            "completion": " morning",
            "sourceLayers": list(request.source_layers),
            "targetLayer": 39,
            "tokens": [
                {
                    "position": 0,
                    "text": "The",
                    "tokenId": 10,
                    "layers": [
                        {
                            "layer": request.source_layers[0],
                            "predictions": [
                                {"token": " day", "tokenId": 11, "probability": 0.5, "rank": 2}
                            ],
                        }
                    ],
                }
            ],
            "timingMs": 1,
            "warning": "research only",
        }


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeRuntime()
        self.service = WorkerService(lambda: self.runtime)

    def test_models_does_not_need_runtime(self):
        never = WorkerService(lambda: self.fail("runtime should not be loaded"))
        result = never.handle({"action": "models"})
        self.assertEqual(len(result["models"]), 3)

    def test_health_lists_models(self):
        result = self.service.handle({"action": "health"})
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["models"]), 3)

    def test_analyze_response_matches_frontend_shape(self):
        result = self.service.handle(
            {
                "action": "analyze",
                "modelId": "talkie-1930-13b-it",
                "prompt": "Tell me",
                "mode": "jacobian",
                "sourceLayers": [27],
                "topK": 5,
                "maxNewTokens": 8,
            }
        )
        self.assertEqual(result["modelId"], "talkie-1930-13b-it")
        self.assertEqual(result["tokens"][0]["layers"][0]["layer"], 27)
        self.assertIn("probability", result["tokens"][0]["layers"][0]["predictions"][0])

    def test_runpod_handler_returns_validation_error(self):
        result = handler({"input": {"action": "analyze", "prompt": "missing model"}})
        self.assertEqual(result["error"]["type"], "validation_error")


if __name__ == "__main__":
    unittest.main()

