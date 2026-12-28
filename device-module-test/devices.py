"""Camera, button and speaker, each as a simulated and a real version."""

import shutil
import subprocess
import wave
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class DeviceError(Exception):
    """A device is missing or did not work."""


class SimulatedCamera:
    """Returns the photos of a folder one after another."""

    def __init__(self, folder):
        self.photos = sorted(p for p in folder.glob("*")
                             if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.photos:
            raise DeviceError(f"no photos in {folder}")
        self.next = 0

    def capture(self):
        path = self.photos[self.next % len(self.photos)]
        self.next += 1
        image = cv2.imread(str(path))
        if image is None:
            raise DeviceError(f"cannot read {path.name}")
        return image

    def close(self):
        pass


class UsbCamera:
    """USB camera that stays open, so that a capture is quick."""

    # Frames the camera stored before the button press, plus a few more so that
    # it can adapt to the current light.
    OLD_FRAMES = 5

    def __init__(self, device, width, height):
        self.device, self.width, self.height = device, width, height
        self.video = None
        self.open()

    def open(self):
        self.close()
        video = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        # USB cameras reach high resolutions only as compressed MJPG video.
        video.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        video.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not video.isOpened():
            video.release()
            raise DeviceError(f"cannot open USB camera {self.device}")
        self.video = video

    def capture(self):
        if self.video is None:
            self.open()  # it failed last time, perhaps it is plugged in again
        for _ in range(self.OLD_FRAMES):
            self.video.grab()
        ok, image = self.video.read()
        if not ok:
            self.close()
            raise DeviceError("USB camera returned no picture")
        return image

    def close(self):
        if self.video is not None:
            self.video.release()
            self.video = None


class SimulatedButton:
    """The Enter key."""

    def wait_for_press(self):
        """Return True for a press, False when the user wants to quit."""
        try:
            return input("\nPress Enter to take a picture, q + Enter to quit: ").strip().lower() != "q"
        except EOFError:
            return False

    def wait_for_release(self):
        pass

    def close(self):
        pass


class GpioButton:
    """Push button between a GPIO pin and ground."""

    def __init__(self, gpio):
        try:
            from gpiozero import Button
            from gpiozero.exc import GPIOZeroError
        except ImportError as error:
            raise DeviceError(f"button library missing ({error}), see README.md") from error
        try:
            # The Pi's internal pull-up is used, so no resistor is needed.
            self.button = Button(gpio, pull_up=True, bounce_time=0.05)
        except (GPIOZeroError, OSError) as error:
            raise DeviceError(f"cannot use GPIO {gpio}: {error}") from error

    def wait_for_press(self):
        self.button.wait_for_press()
        return True

    def wait_for_release(self):
        self.button.wait_for_release()

    def close(self):
        self.button.close()


class SimulatedSpeaker:
    """Prints which sound would be played."""

    def play(self, path):
        with wave.open(str(path)) as sound:
            seconds = sound.getnframes() / sound.getframerate()
        print(f"[speaker] {path.name} ({seconds:.1f} s)")


class SystemSpeaker:
    """Plays on the default sound output of the system."""

    def __init__(self):
        # pw-play belongs to PipeWire, the sound system of Raspberry Pi OS.
        self.player = shutil.which("pw-play") or shutil.which("aplay")
        if self.player is None:
            raise DeviceError("no sound player found (pw-play or aplay)")

    def play(self, path):
        try:
            result = subprocess.run([self.player, str(path)], capture_output=True,
                                    text=True, timeout=30)
        except subprocess.TimeoutExpired as error:
            raise DeviceError("the sound output does not respond") from error
        if result.returncode != 0:
            raise DeviceError(f"cannot play sound: {result.stderr.strip()}")


def create_camera(config):
    if config["camera"] == "simulated":
        return SimulatedCamera(Path(config["simulated_camera_folder"]))
    return UsbCamera(config["usb_camera_device"], config["usb_camera_width"],
                     config["usb_camera_height"])


def create_button(config):
    if config["button"] == "simulated":
        return SimulatedButton()
    return GpioButton(config["button_gpio"])


def create_speaker(config):
    if config["speaker"] == "simulated":
        return SimulatedSpeaker()
    return SystemSpeaker()
