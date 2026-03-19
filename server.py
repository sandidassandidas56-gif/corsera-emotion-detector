"""Flask server for Watson NLU emotion detection."""

from flask import Flask, jsonify, request

from emotion_pkg import detect_emotion

app = Flask(__name__)


@app.route("/emotion", methods=["GET", "POST"])
def emotion():
    """Return emotion scores for the provided text."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        text = data.get("text")
    else:
        text = request.args.get("text")

    if not text or not str(text).strip():
        return jsonify({"error": "text field is required"}), 400

    try:
        result = detect_emotion(text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"result": result})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
