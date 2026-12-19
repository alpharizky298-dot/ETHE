"""ETHE Chat local web application. Run: python app.py"""
from flask import Flask, jsonify, render_template, request

from inference.engine import ETHEChatEngine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


@app.get("/")
def index():
    return render_template("chat.html")


@app.get("/api/status")
def status():
    return jsonify({
        "ready": engine.ready,
        "message": "Model siap." if engine.ready else engine.load_error,
        "device": str(engine.device),
    })


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    history = payload.get("history", [])

    if not message:
        return jsonify({"error": "Tulis pesan terlebih dahulu."}), 400
    if len(message) > 2000:
        return jsonify({"error": "Pesan terlalu panjang (maksimal 2.000 karakter)."}), 400
    if not isinstance(history, list):
        return jsonify({"error": "Format riwayat percakapan tidak valid."}), 400

    try:
        answer = engine.reply(message, history=history)
        return jsonify({"reply": answer, "model": "ETHE"})
    except (RuntimeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 503


engine = ETHEChatEngine()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
