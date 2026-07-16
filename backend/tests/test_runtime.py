import unittest
from types import SimpleNamespace
from unittest.mock import patch

from talkie_jspace.runtime import RuntimeRegistry


class FakeTokenizer:
    all_special_ids = [6]

    def __init__(self):
        self.decode_calls = 0

    pieces = {
        0: "",
        1: "   ",
        2: "\x08",
        3: "\u200b",
        4: "\ufffd",
        5: " ideas",
        6: "<|assistant|>",
        7: ".",
        8: "résumé",
        9: "line\nfeed",
        11: r"\x80",
        12: r"\xray",
    }

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        self.decode_calls += 1
        token_id = token_ids[0]
        if token_id == 10:
            raise KeyError(token_id)
        return self.pieces.get(token_id, f" token{token_id}")


class FakeMask:
    def __init__(self, flags, device):
        self.flags = flags
        self.device = device


class FakeTorch:
    bool = object()

    @staticmethod
    def tensor(flags, *, dtype, device):
        assert dtype is FakeTorch.bool
        return FakeMask(flags, device)


class ReadableVocabularyTests(unittest.TestCase):
    def test_readable_piece_preserves_words_and_visible_punctuation(self):
        self.assertTrue(RuntimeRegistry._is_readable_piece(" ideas"))
        self.assertTrue(RuntimeRegistry._is_readable_piece("."))
        self.assertTrue(RuntimeRegistry._is_readable_piece("résumé"))
        self.assertTrue(RuntimeRegistry._is_readable_piece(r"\xray"))
        self.assertTrue(RuntimeRegistry._is_readable_piece(r"C:\temp"))

    def test_readable_piece_rejects_lossy_invisible_and_whitespace_pieces(self):
        for piece in (
            "",
            "   ",
            "\x08",
            "\u200b",
            "\ufffd",
            "line\nfeed",
            r"\x80",
            r"\xAf",
            r"prefix\x00suffix",
        ):
            with self.subTest(piece=repr(piece)):
                self.assertFalse(RuntimeRegistry._is_readable_piece(piece))

    def test_flags_exclude_special_and_undecodable_ids(self):
        flags = RuntimeRegistry._readable_token_flags(FakeTokenizer(), 11)
        self.assertEqual(
            flags,
            [False, False, False, False, False, True, False, True, True, False, False],
        )

    def test_technical_flags_always_exclude_escaped_byte_labels(self):
        flags = RuntimeRegistry._technical_token_flags(FakeTokenizer(), 13)
        self.assertFalse(flags[10])
        self.assertFalse(flags[11])
        self.assertTrue(flags[12])

    def test_device_mask_is_cached_for_the_loaded_tokenizer(self):
        tokenizer = FakeTokenizer()
        loaded = SimpleNamespace(tokenizer=tokenizer, readable_token_masks=None)
        with patch.dict("sys.modules", {"torch": FakeTorch}):
            first = RuntimeRegistry._readable_token_mask(
                loaded,
                vocab_size=30,
                device="cuda:0",
            )
            decode_calls = tokenizer.decode_calls
            second = RuntimeRegistry._readable_token_mask(
                loaded,
                vocab_size=30,
                device="cuda:0",
            )

        self.assertIs(first, second)
        self.assertEqual(tokenizer.decode_calls, decode_calls)
        self.assertEqual(first.device, "cuda:0")

    def test_technical_mask_is_cached_independently(self):
        tokenizer = FakeTokenizer()
        loaded = SimpleNamespace(tokenizer=tokenizer, technical_token_masks=None)
        with patch.dict("sys.modules", {"torch": FakeTorch}):
            first = RuntimeRegistry._technical_token_mask(
                loaded,
                vocab_size=30,
                device="cuda:0",
            )
            decode_calls = tokenizer.decode_calls
            second = RuntimeRegistry._technical_token_mask(
                loaded,
                vocab_size=30,
                device="cuda:0",
            )

        self.assertIs(first, second)
        self.assertEqual(tokenizer.decode_calls, decode_calls)
        self.assertFalse(first.flags[11])
        self.assertTrue(first.flags[12])


if __name__ == "__main__":
    unittest.main()
