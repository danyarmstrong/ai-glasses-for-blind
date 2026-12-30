"""Tests that need no hardware. Run: python -m unittest -v"""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import devices
import main

CONFIG = Path(__file__).with_name("config.yaml")


class FakeVideo:
    """Stands in for cv2.VideoCapture: a 1 MP camera with 4 stored frames."""

    def __init__(self, works=True):
        self.works, self.frame, self.settings = works, 0, {}

    def set(self, key, value):
        self.settings[key] = value

    def isOpened(self):
        return self.works

    def grab(self):
        self.frame += 1
        return self.works

    def read(self):
        self.frame += 1
        return self.works, np.full((720, 1280, 3), self.frame, np.uint8)

    def release(self):
        pass


class PictureTest(unittest.TestCase):
    def test_square_keeps_whole_picture(self):
        for height, width in ((720, 1280), (1280, 720), (2448, 3264), (480, 640), (100, 100), (1, 2000)):
            result = main.fit_square(np.full((height, width, 3), 255, np.uint8), 640)
            self.assertEqual(result.shape, (640, 640, 3))
        result = main.fit_square(np.full((720, 1280, 3), 255, np.uint8), 640)
        self.assertEqual((result[:, 320, 0] == 255).sum(), 360)  # 16:9 inside a square
        self.assertEqual((result[320, :, 0] == 255).sum(), 640)


class HandlePressTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = main.load_config(CONFIG)
        self.config["capture_folder"] = Path(folder.name) / "new"
        self.speaker = mock.Mock()

    def test_saves_640_file_and_plays_ok(self):
        camera = devices.create_camera(self.config)
        paths = {main.handle_press(camera, self.speaker, self.config) for _ in range(5)}
        self.assertEqual(len(paths), 5)
        for path in paths:
            self.assertEqual(cv2.imread(str(path)).shape, (640, 640, 3))
        self.speaker.play.assert_called_with(self.config["sound_ok"])

    def test_camera_failure_plays_error(self):
        camera = mock.Mock()
        camera.capture.side_effect = devices.DeviceError("unplugged")
        self.assertIsNone(main.handle_press(camera, self.speaker, self.config))
        self.speaker.play.assert_called_once_with(self.config["sound_error"])

    def test_speaker_failure_keeps_picture(self):
        self.speaker.play.side_effect = devices.DeviceError("not connected")
        path = main.handle_press(devices.create_camera(self.config), self.speaker, self.config)
        self.assertTrue(path.is_file())


class UsbCameraTest(unittest.TestCase):
    def test_asks_for_1mp_and_skips_old_frames(self):
        video = FakeVideo()
        with mock.patch("cv2.VideoCapture", return_value=video):
            image = devices.UsbCamera(0, 1280, 720).capture()
        self.assertEqual(image.shape, (720, 1280, 3))
        self.assertGreater(image[0, 0, 0], 4)
        self.assertEqual(video.settings[cv2.CAP_PROP_FRAME_WIDTH], 1280)

    def test_missing_camera(self):
        with mock.patch("cv2.VideoCapture", return_value=FakeVideo(works=False)):
            with self.assertRaises(devices.DeviceError):
                devices.UsbCamera(0, 1280, 720)

    def test_recovers_after_unplugging(self):
        first = FakeVideo()
        with mock.patch("cv2.VideoCapture", side_effect=[first, FakeVideo()]):
            camera = devices.UsbCamera(0, 1280, 720)
            first.works = False
            with self.assertRaises(devices.DeviceError):
                camera.capture()
            self.assertEqual(camera.capture().shape, (720, 1280, 3))


class GpioButtonTest(unittest.TestCase):
    """Runs the real button code on gpiozero's simulated pins."""

    def setUp(self):
        from gpiozero import Device
        from gpiozero.pins.mock import MockFactory
        Device.pin_factory = MockFactory()
        self.addCleanup(Device.pin_factory.reset)
        self.button = devices.GpioButton(17)
        self.addCleanup(self.button.close)
        self.pin = Device.pin_factory.pin(17)

    def test_press_and_release(self):
        events = []

        def wait():
            self.button.wait_for_press()
            events.append("press")
            self.button.wait_for_release()
            events.append("release")

        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        time.sleep(0.2)
        self.assertEqual(events, [])
        self.pin.drive_low()  # pressed: connected to ground
        time.sleep(0.3)
        self.assertEqual(events, ["press"])
        self.pin.drive_high()
        thread.join(2)
        self.assertEqual(events, ["press", "release"])


class SystemSpeakerTest(unittest.TestCase):
    def test_no_player(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(devices.DeviceError):
                devices.SystemSpeaker()

    def test_result_of_player(self):
        with mock.patch("shutil.which", return_value="/bin/true"):
            devices.SystemSpeaker().play(Path("x.wav"))
        with mock.patch("shutil.which", return_value="/bin/false"):
            with self.assertRaises(devices.DeviceError):
                devices.SystemSpeaker().play(Path("x.wav"))


if __name__ == "__main__":
    unittest.main()
