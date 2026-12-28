"""When the button is pressed, save a picture and play a sound.

Usage: python main.py [--config config.yaml]
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

from devices import DeviceError, create_button, create_camera, create_speaker
from pictures import fit_square, save_picture

CHOICES = {
    "camera": ("simulated", "usb"),
    "button": ("simulated", "gpio"),
    "speaker": ("simulated", "system"),
}
PATHS = ("simulated_camera_folder", "capture_folder", "sound_ok", "sound_error")
NUMBERS = {"usb_camera_device": 0, "usb_camera_width": 1, "usb_camera_height": 1,
           "button_gpio": 0, "image_size": 1}  # name: smallest allowed value


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")
    missing = [key for key in (*CHOICES, *PATHS, *NUMBERS) if key not in config]
    if missing:
        raise ValueError(f"missing settings: {', '.join(missing)}")
    for key, allowed in CHOICES.items():
        if config[key] not in allowed:
            raise ValueError(f"{key} must be {' or '.join(allowed)}")
    for key, smallest in NUMBERS.items():
        if type(config[key]) is not int or config[key] < smallest:
            raise ValueError(f"{key} must be a whole number of {smallest} or more")
    base = Path(path).resolve().parent
    for key in PATHS:
        config[key] = base / Path(str(config[key])).expanduser()
    for key in ("sound_ok", "sound_error"):
        if not config[key].is_file():
            raise ValueError(f"{key} not found: {config[key]}")
    return config


def handle_press(camera, speaker, config):
    """Take, save and confirm one picture. Returns its path, None on failure."""
    start = time.perf_counter()
    path = None
    try:
        image = camera.capture()
        path = save_picture(fit_square(image, config["image_size"]),
                            config["capture_folder"])
        print(f"Saved {path.name}, {image.shape[1]}x{image.shape[0]} -> "
              f"{config['image_size']}x{config['image_size']}, "
              f"{(time.perf_counter() - start) * 1000:.0f} ms")
    except (DeviceError, OSError, cv2.error) as error:
        print(f"Picture failed: {error}", file=sys.stderr)
    # The wearer cannot see messages, so a failure needs its own sound.
    try:
        speaker.play(config["sound_ok"] if path else config["sound_error"])
    except (DeviceError, OSError) as error:
        print(f"Speaker failed: {error}", file=sys.stderr)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Config error: {error}")

    camera = button = None
    try:
        speaker = create_speaker(config)
        camera = create_camera(config)
        button = create_button(config)
        print(f"Ready. Camera: {config['camera']}, button: {config['button']}, "
              f"speaker: {config['speaker']}", flush=True)
        while button.wait_for_press():
            handle_press(camera, speaker, config)
            button.wait_for_release()  # holding the button takes one picture only
    except DeviceError as error:
        sys.exit(f"Device error: {error}")
    except KeyboardInterrupt:
        print()
    finally:
        for device in (camera, button):
            if device:
                device.close()


if __name__ == "__main__":
    main()
