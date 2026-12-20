import unittest

from tokenizer.sentencepiece_tokenizer import SentencePieceTokenizer


class FakeSentencePieceProcessor:
    def get_piece_size(self):
        return 4

    def encode(self, text, out_type=int):
        return [1, 2] if text else []

    def decode(self, token_ids):
        return " ".join(str(token_id) for token_id in token_ids)


class SentencePieceTokenizerTests(unittest.TestCase):
    def test_encode_returns_integer_ids(self):
        tokenizer = SentencePieceTokenizer(
            "unused.model", processor=FakeSentencePieceProcessor()
        )
        self.assertEqual(tokenizer.encode("ETHE"), [1, 2])
        self.assertEqual(tokenizer.vocab_size, 4)

    def test_decode_accepts_integer_like_ids(self):
        tokenizer = SentencePieceTokenizer(
            "unused.model", processor=FakeSentencePieceProcessor()
        )
        self.assertEqual(tokenizer.decode([1, 2]), "1 2")

    def test_non_string_input_is_rejected(self):
        tokenizer = SentencePieceTokenizer(
            "unused.model", processor=FakeSentencePieceProcessor()
        )
        with self.assertRaises(TypeError):
            tokenizer.encode(123)


if __name__ == "__main__":
    unittest.main()
