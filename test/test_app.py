"""Flask API validation and response tests."""
import unittest

from app import create_app


class FakeEngine:
    ready = True
    load_error = None
    device = "cpu"

    def reply(self, message, history=None):
        return "Balasan ETHE"


class AppApiTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(FakeEngine()).test_client()

    def test_status_endpoint(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ready"])

    def test_chat_success(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "Halo", "history": []},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["reply"], "Balasan ETHE")

    def test_empty_message_rejected(self):
        response = self.client.post("/api/chat", json={"message": " "})
        self.assertEqual(response.status_code, 400)

    def test_oversized_history_rejected(self):
        history = [{"role": "user", "content": "x"}] * 9
        response = self.client.post(
            "/api/chat",
            json={"message": "Halo", "history": history},
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_history_role_rejected(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "Halo", "history": [{"role": "system", "content": "x"}]},
        )
        self.assertEqual(response.status_code, 400)

    def test_model_not_ready_returns_json_error(self):
        class OfflineEngine(FakeEngine):
            ready = False
            load_error = "Checkpoint tidak ditemukan."

        response = create_app(OfflineEngine()).test_client().post(
            "/api/chat", json={"message": "Halo"}
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
