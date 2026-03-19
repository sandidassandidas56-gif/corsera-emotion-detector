"""Watson NLU emotion detection helper."""

import os
from typing import Dict

from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_watson.natural_language_understanding_v1 import EmotionOptions, Features


def _get_nlu_client() -> NaturalLanguageUnderstandingV1:
    api_key = os.getenv("WATSON_NLU_APIKEY")
    service_url = os.getenv("WATSON_NLU_URL")
    version = os.getenv("WATSON_NLU_VERSION", "2021-08-01")

    if not api_key or not service_url:
        raise RuntimeError(
            "Missing Watson NLU credentials. Set WATSON_NLU_APIKEY and WATSON_NLU_URL."
        )

    authenticator = IAMAuthenticator(api_key)
    nlu = NaturalLanguageUnderstandingV1(
        version=version,
        authenticator=authenticator,
    )
    nlu.set_service_url(service_url)
    return nlu


def _format_emotions(emotions: Dict[str, float]) -> str:
    ordered_keys = ["anger", "disgust", "fear", "joy", "sadness"]
    parts = [f"{key}: {emotions.get(key, 0.0):.3f}" for key in ordered_keys]
    return ", ".join(parts)


def detect_emotion(text: str) -> str:
    """Return formatted emotion scores from Watson NLU."""
    if not text or not text.strip():
        raise ValueError("Text is required for emotion detection.")

    nlu = _get_nlu_client()
    response = nlu.analyze(
        text=text,
        features=Features(emotion=EmotionOptions()),
    ).get_result()

    emotions = response["emotion"]["document"]["emotion"]
    return _format_emotions(emotions)


if __name__ == "__main__":
    SAMPLE_TEXT = "I love this product, but the delivery made me angry."
    print(detect_emotion(SAMPLE_TEXT))
