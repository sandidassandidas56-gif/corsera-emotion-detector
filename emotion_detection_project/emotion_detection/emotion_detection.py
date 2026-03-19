"""Local emotion detection using a transformer model."""

from typing import Dict, List

from transformers import pipeline


MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
TARGET_LABELS = ("anger", "disgust", "fear", "joy", "sadness")
_EMOTION_PIPELINE = None


def _get_pipeline():
    global _EMOTION_PIPELINE
    if _EMOTION_PIPELINE is None:
        _EMOTION_PIPELINE = pipeline(
            "text-classification",
            model=MODEL_NAME,
            return_all_scores=True,
        )
    return _EMOTION_PIPELINE


def _normalize_scores(scores: List[Dict[str, float]]) -> Dict[str, float]:
    output = {label: 0.0 for label in TARGET_LABELS}
    id_to_label = {}
    if _EMOTION_PIPELINE is not None:
        id_to_label = getattr(_EMOTION_PIPELINE.model.config, "id2label", {})
    for item in scores:
        raw_label = item.get("label", "")
        if raw_label.upper().startswith("LABEL_"):
            try:
                idx = int(raw_label.split("_")[-1])
                raw_label = id_to_label.get(idx, raw_label)
            except ValueError:
                pass
        label = str(raw_label).lower()
        if label in output:
            output[label] = float(item.get("score", 0.0))
    return output


def _format_emotions(emotions: Dict[str, float]) -> str:
    return (
        f"anger: {emotions.get('anger', 0.0):.3f}, "
        f"disgust: {emotions.get('disgust', 0.0):.3f}, "
        f"fear: {emotions.get('fear', 0.0):.3f}, "
        f"joy: {emotions.get('joy', 0.0):.3f}, "
        f"sadness: {emotions.get('sadness', 0.0):.3f}"
    )


def emotion_detector(text: str) -> str:
    if not text or not text.strip():
        return "Invalid text! Please try again!"

    emotions = emotion_detector_raw(text)
    return _format_emotions(emotions)


def emotion_detector_raw(text: str) -> Dict[str, float]:
    if not text or not text.strip():
        return {}

    classifier = _get_pipeline()
    raw_result = classifier(text, top_k=None)
    if isinstance(raw_result, list) and raw_result:
        if isinstance(raw_result[0], list):
            scores = raw_result[0]
        else:
            scores = raw_result
    elif isinstance(raw_result, dict):
        scores = [raw_result]
    else:
        scores = []
    return _normalize_scores(scores)


if __name__ == "__main__":
    print(emotion_detector(""))
