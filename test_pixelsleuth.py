"""Small checks for Pixel Sleuth response wiring and missing-weight safety."""

import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pixelsleuth


class FakeImage:
    size = (224, 224)


class PixelSleuthTests(unittest.TestCase):
    def test_missing_classifier_head_fails_before_model_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "classifier head is missing"):
                pixelsleuth._classify(FakeImage(), Path(directory) / "missing.pth")

    def test_response_uses_detector_label_for_both_explanations(self):
        with patch.object(pixelsleuth, "_classify", return_value=0.8), patch.object(
            pixelsleuth, "_explain_pair_shared",
            return_value=("Detailed evidence", "Simple reason")
        ) as explain:
            result = pixelsleuth.predict(FakeImage(), Path("head.pth"))
        self.assertEqual(result["prediction"], "Fake")
        self.assertEqual(result["simple_explanation"], "Simple reason")
        self.assertEqual(result["complex_explanation"], "Detailed evidence")
        explain.assert_called_once()
        self.assertEqual(explain.call_args.args[1], "Fake")

    def test_hybrid_names_omnidfa_as_detector(self):
        fake_inference = types.SimpleNamespace(predict=lambda image: {
            "prediction": "Real", "real_similarity": 0.996,
            "real_threshold": 0.9916,
        })
        with patch.dict("sys.modules", {"inference": fake_inference}), patch.object(
            pixelsleuth, "_explain_pair_shared", return_value=("Detailed", "Simple")
        ):
            result = pixelsleuth.predict(FakeImage(), detector="omnidfa")
        self.assertEqual(result["prediction"], "Real")
        self.assertIn("OmniDFA", result["detector"])
        self.assertNotIn("fake_score", result)


if __name__ == "__main__":
    unittest.main()
