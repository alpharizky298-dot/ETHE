"""ETHE v0.3 regression tests. Run: python test/test.py"""
import os
import sys
import tempfile
import unittest

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.tokenizer import CharacterTokenizer
from training.dataset import TextDataset


class TokenizerTests(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        text = "Hello ETHE — belajar AI."
        tokenizer = CharacterTokenizer(text=text)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_save_load_round_trip(self):
        text = "ETHE v0.3"
        tokenizer = CharacterTokenizer(text=text)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "vocab.json")
            tokenizer.save(path)
            restored = CharacterTokenizer.load(path)
        self.assertEqual(restored.encode(text), tokenizer.encode(text))
        self.assertEqual(restored.vocab_size, tokenizer.vocab_size)

    def test_unknown_character_is_reported(self):
        tokenizer = CharacterTokenizer(text="abc")
        with self.assertRaises(ValueError):
            tokenizer.encode("z")


class DatasetTests(unittest.TestCase):
    def test_chronological_split_covers_validation_vocabulary(self):
        from training.train import split_text

        text = "abcdefg" * 200 + "0" + "abcdefg" * 20
        train_text, validation_text = split_text(
            text, validation_ratio=0.1, block_size=128
        )
        self.assertLess(text.index("0"), len(train_text))
        self.assertTrue(set(validation_text).issubset(set(train_text)))
        self.assertGreater(len(validation_text), 128)
        self.assertEqual(train_text + validation_text, text)

    def test_next_character_windows(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        tokenizer = CharacterTokenizer(text=text)
        dataset = TextDataset(text, tokenizer, block_size=5)
        x, y = dataset[0]
        self.assertEqual(tuple(x.shape), (5,))
        self.assertEqual(tuple(y.shape), (5,))
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)
        self.assertTrue(torch.equal(x[1:], y[:-1]))

    def test_short_text_is_rejected(self):
        tokenizer = CharacterTokenizer(text="short")
        with self.assertRaises(ValueError):
            TextDataset("short", tokenizer, block_size=5)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = AetherConfig(
            vocab_size=32,
            embedding_dim=32,
            num_layers=2,
            num_heads=4,
            context_length=8,
            dropout=0.0,
        )
        self.model = AetherModel(self.config)
        self.model.eval()

    def test_config_round_trip(self):
        restored = AetherConfig.from_dict(self.config.to_dict())
        self.assertEqual(restored.to_dict(), self.config.to_dict())

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            AetherConfig(vocab_size=10, embedding_dim=30, num_heads=4)

    def test_forward_shape(self):
        tokens = torch.randint(0, self.config.vocab_size, (2, 8))
        with torch.no_grad():
            logits = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, self.config.vocab_size))

    def test_causal_attention_does_not_read_future_tokens(self):
        first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed_future = torch.tensor([[1, 2, 3, 4, 9, 10, 11, 12]])
        with torch.no_grad():
            first_logits = self.model(first)
            changed_logits = self.model(changed_future)
        self.assertTrue(torch.allclose(first_logits[:, :4], changed_logits[:, :4], atol=1e-6))

    def test_context_limit_is_enforced(self):
        tokens = torch.randint(0, self.config.vocab_size, (1, 9))
        with self.assertRaises(ValueError):
            self.model(tokens)

    def test_generation_length(self):
        prompt = torch.randint(0, self.config.vocab_size, (1, 5))
        with torch.no_grad():
            generated = self.model.generate(prompt, max_new_tokens=4, temperature=0.8)
        self.assertEqual(tuple(generated.shape), (1, 9))

    def test_zero_temperature_is_greedy_and_repeatable(self):
        prompt = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            first = self.model.generate(prompt.clone(), max_new_tokens=5, temperature=0.0)
            second = self.model.generate(prompt.clone(), max_new_tokens=5, temperature=0.0)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main(verbosity=2)
