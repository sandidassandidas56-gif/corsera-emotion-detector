"""Unit tests for emotion detection."""

import unittest
from unittest.mock import MagicMock, patch

from emotion_detection import detect_emotion


class TestEmotionDetection(unittest.TestCase):
    @patch("emotion_detection._get_nlu_client")
    def test_detect_emotion_formats_output(self, mock_get_client):
        fake_response = {
            "emotion": {
                "document": {
                    "emotion": {
                        "anger": 0.1,
                        "disgust": 0.2,
                        "fear": 0.3,
                        "joy": 0.4,
                        "sadness": 0.5,
                    }
                }
            }
        }

        fake_client = MagicMock()
        fake_client.analyze.return_value.get_result.return_value = fake_response
        mock_get_client.return_value = fake_client

        result = detect_emotion("test text")
        self.assertEqual(
            result,
            "anger: 0.100, disgust: 0.200, fear: 0.300, joy: 0.400, sadness: 0.500",
        )

    def test_detect_emotion_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            detect_emotion("  ")


if __name__ == "__main__":
    unittest.main()
