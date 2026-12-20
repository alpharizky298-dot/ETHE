"""Local ETHE chat web application."""
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference.engine import ETHEChatEngine

MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_ITEM_CHARS = 1500
MAX_REQUEST_BYTES = 64 * 1024


def create_app(model_engine=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    active_engine = model_engine if model_engine is not None else ETHEChatEngine()

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify({"error": "Permintaan terlalu besar."}), 413

    @app.get("/")
    def index():
        return render_template("chat.html")

    @app.get("/api/status")
    def status():
        return jsonify({
            "ready": active_engine.ready,
            "message": "Model siap." if active_engine.ready else active_engine.load_error,
            "device": str(active_engine.device),
        })

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Body harus berupa JSON object."}), 400

        message = payload.get("message")
        history = payload.get("history", [])
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Tulis pesan terlebih dahulu."}), 400
        if len(message) > MAX_MESSAGE_CHARS:
            return jsonify({"error": "Pesan terlalu panjang (maksimal 2.000 karakter)."}), 400
        if not isinstance(history, list) or len(history) > MAX_HISTORY_MESSAGES:
            return jsonify({"error": "Riwayat percakapan tidak valid atau terlalu panjang."}), 400

        clean_history = []
        for item in history:
            if not isinstance(item, dict):
                return jsonify({"error": "Format riwayat percakapan tidak valid."}), 400
            role = item.get("role")
            content = item.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                return jsonify({"error": "Format pesan dalam riwayat tidak valid."}), 400
            if len(content) > MAX_HISTORY_ITEM_CHARS:
                return jsonify({"error": "Pesan dalam riwayat terlalu panjang."}), 400
            clean_history.append({"role": role, "content": content})

        if not active_engine.ready:
            return jsonify({"error": "Model ETHE belum siap.", "detail": active_engine.load_error}), 503
        try:
            answer = active_engine.reply(message, history=clean_history)
            return jsonify({"reply": answer, "model": "ETHE"})
        except (RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    app.extensions["ethe_engine"] = active_engine
    return app


engine = ETHEChatEngine()
app = create_app(engine)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
