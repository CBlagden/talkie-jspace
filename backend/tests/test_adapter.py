import unittest

from talkie_jspace.talkie_adapter import TalkieTransformersLensModel


class FakeParameter:
    def __init__(self):
        self.requires_grad = True

    def requires_grad_(self, enabled):
        self.requires_grad = enabled


class FakeConfig:
    n_layer = 40
    n_embd = 5120


class FakeEmbed:
    class Weight:
        device = "fake:0"

    weight = Weight()


class FakeHead:
    class Weight:
        dtype = "fake-bf16"

    weight = Weight()


class FakeCausalLM:
    def __init__(self):
        self.embed = FakeEmbed()
        self.blocks = [object()] * 40
        self.lm_head = FakeHead()
        self.config = FakeConfig()
        self.parameter = FakeParameter()
        self.eval_called = False

    def eval(self):
        self.eval_called = True

    def parameters(self):
        return [self.parameter]


class AdapterTests(unittest.TestCase):
    def test_root_layout_is_exposed_as_lens_model(self):
        model = FakeCausalLM()
        tokenizer = object()
        adapter = TalkieTransformersLensModel(model, tokenizer)
        self.assertEqual(adapter.n_layers, 40)
        self.assertEqual(adapter.d_model, 5120)
        self.assertEqual(adapter.layers, model.blocks)
        self.assertEqual(adapter.input_device, "fake:0")
        self.assertIs(adapter.tokenizer, tokenizer)
        self.assertTrue(model.eval_called)
        self.assertFalse(model.parameter.requires_grad)

    def test_rejects_non_talkie_layout(self):
        with self.assertRaisesRegex(TypeError, "embed and blocks"):
            TalkieTransformersLensModel(object(), object())


if __name__ == "__main__":
    unittest.main()
