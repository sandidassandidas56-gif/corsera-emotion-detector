"""Unit tests for emotion detector."""

import unittest
from unittest.mock import patch

from emotion_detection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    @patch("emotion_detection.emotion_detection.pipeline")
    def test_valid_input(self, mock_pipeline):
        fake_scores = [
            {"label": "anger", "score": 0.1},
            {"label": "disgust", "score": 0.2},
            {"label": "fear", "score": 0.3},
            {"label": "joy", "score": 0.4},
            {"label": "sadness", "score": 0.5},
        ]

        mock_pipeline.return_value.return_value = [fake_scores]
        result = emotion_detector("test text")
        self.assertEqual(
            result,
            "anger: 0.100, disgust: 0.200, fear: 0.300, joy: 0.400, sadness: 0.500",
        )

    def test_empty_input(self):
        result = emotion_detector("  ")
        self.assertEqual(result, "Invalid text! Please try again!")


if __name__ == "__main__":
    unittest.main()
