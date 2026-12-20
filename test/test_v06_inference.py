"""Integration tests against the published ETHE v0.6 artifacts."""
import unittest

from inference.engine import ETHEChatEngine


class ETHEV06IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ETHEChatEngine(device="cpu")

    def test_published_checkpoint_and_tokenizer_load(self):
        self.assertTrue(self.engine.ready, self.engine.load_error)
        self.assertEqual(self.engine.tokenizer.vocab_size, self.engine.model.config.vocab_size)
        self.assertEqual(self.engine.model.config.embedding_dim, 128)
        self.assertEqual(self.engine.model.config.num_layers, 4)
        self.assertEqual(self.engine.model.config.num_heads, 4)
        self.assertEqual(self.engine.model.config.context_length, 128)

    def test_model_generates_text(self):
        self.assertTrue(self.engine.ready, self.engine.load_error)
        answer = self.engine.reply("Apa itu AI?", max_new_tokens=2)
        self.assertIsInstance(answer, str)
        self.assertTrue(answer.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
