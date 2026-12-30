"""Tests with the real models and simulated devices. Needs Ollama. Run: python -m unittest -v"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import glasses
from buttons import DOUBLE, LONG, SHORT
from devices import DeviceError


class GlassesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        config = glasses.load_config(Path(__file__).with_name("config.yaml"))
        config["results_folder"] = Path(folder.name)
        # The tests must not depend on which real devices are switched on.
        load = glasses.device_main.load_config
        simulated = {"camera": "simulated", "button": "simulated", "speaker": "simulated"}
        with mock.patch.object(glasses.device_main, "load_config",
                               lambda path: load(path) | simulated):
            cls.app = glasses.Glasses(config)
        cls.addClassCleanup(cls.app.close)
        cls.photo = cv2.imread(
            str(cls.app.devices["simulated_camera_folder"] / "street_bus.jpg"))

    def press(self, image=None, error=None, press=SHORT):
        for file in self.app.results.glob("capture_*"):
            file.unlink()
        self.app.camera = mock.Mock()
        self.app.camera.capture.return_value = image
        self.app.camera.capture.side_effect = error
        self.app.speaker = mock.Mock()
        text = self.app.handle_press(press)
        self.played = [call.args[0].name for call in self.app.speaker.play.call_args_list]
        self.files = {file.suffix: file for file in self.app.results.glob("capture_*")}
        return text

    def test_picture_text_and_speech(self):
        text = self.press(self.photo)
        self.assertIn("Bus", text)
        self.assertEqual(set(self.files), {".jpg", ".txt", ".wav"})
        self.assertEqual(self.played, ["ok.wav", self.files[".wav"].name])
        self.assertEqual(cv2.imread(str(self.files[".jpg"])).shape, (640, 640, 3))
        self.assertIn(text, self.files[".txt"].read_text())

    def test_8mp_picture_gives_same_objects(self):
        names = [part.split(",")[0] for part in self.press(self.photo).split(". ")]
        large = cv2.resize(self.photo, (2448, 2448), interpolation=cv2.INTER_CUBIC)
        large_names = [part.split(",")[0] for part in self.press(large).split(". ")]
        self.assertEqual(sorted(names), sorted(large_names))

    def test_gray_bars_do_not_shift_positions(self):
        # Detection must get the wide picture itself, not the square one with bars.
        wide = self.photo[180:480]
        with mock.patch.object(glasses.detect, "detect", return_value=([], {"m": 1})) as run:
            self.press(wide)
        self.assertEqual(run.call_args.args[2].size, (612, 300))

    def test_empty_scene(self):
        self.assertEqual(self.press(np.full((480, 640, 3), 128, np.uint8)),
                         "No objects detected.")

    def test_camera_failure(self):
        self.assertIsNone(self.press(error=DeviceError("unplugged")))
        self.assertEqual(self.played, ["error.wav"])
        self.assertIn("Bus", self.press(self.photo))  # works again afterwards

    def test_detection_failure(self):
        with mock.patch.object(glasses.detect, "detect", side_effect=RuntimeError("x")):
            self.assertIsNone(self.press(self.photo))
        self.assertEqual(self.played, ["ok.wav", "error.wav"])

    def test_speaker_failure(self):
        self.app.camera = mock.Mock()
        self.app.camera.capture.return_value = self.photo
        self.app.speaker = mock.Mock()
        self.app.speaker.play.side_effect = DeviceError("not connected")
        self.assertIn("Bus", self.app.handle_press())

    def test_long_press_describes_scene(self):
        with mock.patch.object(glasses.detect, "detect") as objects:
            text = self.press(self.photo, press=LONG)
        objects.assert_not_called()
        self.assertIn("bus", text.lower())
        self.assertEqual(set(self.files), {".jpg", ".txt", ".wav"})
        self.assertEqual(self.played, ["describing.wav", self.files[".wav"].name])
        self.assertIn(text, self.files[".txt"].read_text())

    def test_double_press_checks_the_way(self):
        photo = cv2.imread(str(glasses.PROJECT / "navigation-module-test" / "input"
                               / "stairs_down_metro.jpg"))
        with mock.patch.object(glasses.detect, "detect") as objects:
            text = self.press(photo, press=DOUBLE)
        objects.assert_not_called()
        self.assertTrue(text.startswith("Warning: stairs ahead"), text)
        self.assertEqual(self.played, ["checking.wav", self.files[".wav"].name])
        self.assertIn(text, self.files[".txt"].read_text())
        self.assertEqual(len(list(self.app.results.glob("capture_*_guide.jpg"))), 1)

    def test_guide_failure(self):
        with mock.patch.object(glasses.navigate, "guide", side_effect=RuntimeError("x")):
            self.assertIsNone(self.press(self.photo, press=DOUBLE))
        self.assertEqual(self.played, ["checking.wav", "error.wav"])

    def test_short_press_does_not_use_scene_model(self):
        with mock.patch.object(glasses.scene, "describe") as describe:
            self.assertIn("Bus", self.press(self.photo))
        describe.assert_not_called()

    def test_without_ollama(self):
        offline = self.app.scene | {"ollama_url": "http://127.0.0.1:9"}
        with mock.patch.object(self.app, "scene", offline):
            self.assertIsNone(self.press(self.photo, press=LONG))
            self.assertEqual(self.played, ["describing.wav", "error.wav"])
            self.assertIn("Bus", self.press(self.photo))
        self.assertIsNotNone(self.press(self.photo, press=LONG))  # available again


if __name__ == "__main__":
    unittest.main()
