"""Flask app for emotion detection."""

from flask import Flask, request

from emotion_detection import emotion_detector

app = Flask(__name__)


@app.route("/")
def index():
    return "Emotion Detection API. Use /emotion?text=your_text"


@app.route("/emotion")
def emotion():
    text = request.args.get("text", "")
    result = emotion_detector(text)
    return result


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
