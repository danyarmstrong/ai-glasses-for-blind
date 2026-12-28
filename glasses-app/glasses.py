"""Press the button: take a picture, detect objects and speak what is there.

Usage: python glasses.py [--config config.yaml]
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import yaml
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
for module in ("yolo-module-test", "device-module-test", "tts-module-test"):
    sys.path.insert(0, str(PROJECT / module))

import detect
import main as device_main
import speak
from devices import DeviceError, create_button, create_camera, create_speaker
from pictures import fit_square, save_picture


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")
    base = Path(path).resolve().parent
    for key in ("detection_config", "device_config", "speech_config", "results_folder"):
        if key not in config:
            raise ValueError(f"missing setting: {key}")
        config[key] = base / Path(str(config[key])).expanduser()
    return config


def shrink(image, size):
    """Scale down so that the longest side is at most size pixels."""
    scale = size / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class Glasses:
    def __init__(self, config):
        self.results = config["results_folder"]
        self.detection = detect.load_config(config["detection_config"])
        self.devices = device_main.load_config(config["device_config"])
        self.speech = speak.load_config(config["speech_config"])

        self.speaker = create_speaker(self.devices)
        self.camera = create_camera(self.devices)
        try:
            self.load_models()
        except BaseException:
            self.camera.close()
            raise

    def load_models(self):
        settings = self.detection
        self.model = detect.load_model(
            settings["model"], "detect", settings["image_size"], settings)
        self.depth_model = None
        if settings["depth_model"]:
            self.depth_model = detect.load_model(
                settings["depth_model"], "depth", settings["depth_image_size"], settings)
        self.voice = speak.load_voice(self.speech["voice"], self.speech["cpu_threads"])

    def play(self, path):
        try:
            self.speaker.play(path)
        except (DeviceError, OSError) as error:
            print(f"Speaker failed: {error}", file=sys.stderr)

    def say(self, text, path):
        """Create the speech file and return the milliseconds this took."""
        start = time.perf_counter()
        sound, _ = speak.synthesize(
            self.voice, text, self.speech["speed"], self.speech["volume"])
        path.write_bytes(sound)
        return (time.perf_counter() - start) * 1000

    def announce_ready(self):
        """Loading takes a while and the wearer cannot see when it is done."""
        self.results.mkdir(parents=True, exist_ok=True)
        path = self.results / "ready.wav"
        self.say("Ready.", path)
        self.play(path)

    def handle_press(self):
        """Describe the scene. Returns the text, or None if it failed."""
        start = time.perf_counter()
        confirmation = None
        try:
            image = self.camera.capture()
            picture = save_picture(
                fit_square(image, self.devices["image_size"]), self.results)
            # Confirm the picture right away, while the models are working.
            confirmation = threading.Thread(target=self.play, args=(self.devices["sound_ok"],))
            confirmation.start()

            # Without the gray bars of the saved picture: they would shift the
            # positions and disturb the distances.
            small = shrink(image, self.detection["image_size"])
            small = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            objects, times = detect.detect(
                self.model, self.depth_model, small, self.detection)
            text = detect.describe(objects, self.detection["wording"] == "short")

            speech = picture.with_suffix(".wav")
            speech_ms = self.say(text, speech)
            total_ms = (time.perf_counter() - start) * 1000
            report = detect.format_report(picture.name, objects, times, self.detection)
            report += f"Speech: {speech_ms:.0f} ms\nButton press to speech: {total_ms:.0f} ms\n"
            picture.with_suffix(".txt").write_text(report, encoding="utf-8")
        except (DeviceError, OSError, RuntimeError, ValueError, cv2.error) as error:
            print(f"Failed: {error}", file=sys.stderr)
            if confirmation:
                confirmation.join()
            self.play(self.devices["sound_error"])
            return None

        confirmation.join()
        print(f"{text}\n({picture.name}, {total_ms:.0f} ms)")
        self.play(speech)
        return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()

    glasses = button = None
    try:
        glasses = Glasses(load_config(args.config))
        button = create_button(glasses.devices)
        glasses.announce_ready()
        print("Ready.", flush=True)
        while button.wait_for_press():
            glasses.handle_press()
            button.wait_for_release()
    except (DeviceError, OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Cannot start: {error}")
    except KeyboardInterrupt:
        print()
    finally:
        if button:
            button.close()
        if glasses:
            glasses.camera.close()


if __name__ == "__main__":
    main()
