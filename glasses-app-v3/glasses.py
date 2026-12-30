"""Short press: objects and distances. Long press: describe the scene. Double press:
tell what is in the way ahead, left and right.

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
for module in ("yolo-module-test", "vlm-module-test", "navigation-module-test",
               "device-module-test", "tts-module-test"):
    sys.path.insert(0, str(PROJECT / module))

import describe as scene
import detect
import main as device_main
import navigate
import speak
from buttons import DOUBLE, LONG, SHORT, create_button
from devices import DeviceError, create_camera, create_speaker
from pictures import fit_square, save_picture


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")
    base = Path(path).resolve().parent
    for key in ("detection_config", "scene_config", "guide_config", "device_config",
                "speech_config", "results_folder"):
        if key not in config:
            raise ValueError(f"missing setting: {key}")
        config[key] = base / Path(str(config[key])).expanduser()
    for key in ("long_press_seconds", "double_press_seconds"):
        if type(config.get(key)) not in (int, float) or not 0 < config[key] <= 10:
            raise ValueError(f"{key} must be a number above 0, at most 10")
    return config


def shrink(image, size):
    """Scale down so that the longest side is at most size pixels."""
    scale = size / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


class Glasses:
    def __init__(self, config):
        self.results = config["results_folder"]
        self.detection = detect.load_config(config["detection_config"])
        self.scene = scene.load_config(config["scene_config"])
        # Loading takes long, so keep the model in memory while this program runs.
        self.scene["keep_alive"] = -1
        self.guide = navigate.load_config(config["guide_config"])
        # It is the same camera, so the correction must be the same too.
        self.guide["distance_scale"] = self.detection["distance_scale"]
        self.devices = device_main.load_config(config["device_config"])
        self.speech = speak.load_config(config["speech_config"])

        self.speaker = create_speaker(self.devices)
        self.camera = create_camera(self.devices)
        try:
            self.load_models()
        except BaseException:
            self.close()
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
        self.results.mkdir(parents=True, exist_ok=True)
        self.guide_models = navigate.load_models(self.guide)
        # Every kind of press confirms the picture with its own sound, so the wearer
        # knows which one was understood.
        self.confirmations = {SHORT: self.devices["sound_ok"]}
        for press, name, text in ((LONG, "describing.wav", "Describing the scene."),
                                  (DOUBLE, "checking.wav", "Checking the way.")):
            self.confirmations[press] = self.results / name
            self.say(text, self.confirmations[press])

        # Short presses must keep working without the scene model. Long presses
        # try it again each time, so it may also become available later.
        self.scene_ready = True
        try:
            scene.load_model(self.scene)
        except scene.ModelError as error:
            print(f"Scene description not available: {error}", file=sys.stderr)
            self.scene_ready = False

    def close(self):
        self.camera.close()
        try:  # free the memory of the scene model
            scene.call_ollama("/api/generate", {
                "model": self.scene["model"], "keep_alive": 0}, self.scene)
        except scene.ModelError:
            pass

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
        path = self.results / "ready.wav"
        self.say("Ready." if self.scene_ready
                 else "Ready. Scene description is not available.", path)
        self.play(path)

    # All get the picture without the gray bars of the saved one: they would
    # shift the positions and disturb the distances.

    def find_objects(self, image, name):
        """Return (text to speak, report)."""
        small = shrink(image, self.detection["image_size"])
        objects, times = detect.detect(self.model, self.depth_model, small, self.detection)
        text = detect.describe(objects, self.detection["wording"] == "short")
        return text, detect.format_report(name, objects, times, self.detection)

    def describe_scene(self, image, name):
        """Return (text to speak, report)."""
        small = shrink(image, self.scene["image_size"])
        text, times = scene.describe(small, self.scene)
        return text, scene.format_report(name, text, times, self.scene)

    def check_way(self, image, name):
        """Return (text to speak, report)."""
        small = shrink(image, self.guide["scene_image_size"])
        ways, warnings, cells, times = navigate.guide(self.guide_models, small, self.guide)
        text = navigate.describe(ways, warnings)
        if self.guide["save_pictures"]:
            navigate.draw(small, cells).save(
                self.results / f"{Path(name).stem}_guide.jpg", quality=90)
        return text, navigate.format_report(name, text, times)

    def handle_press(self, press=SHORT):
        """Take a picture and speak about it. Returns the text, None if it failed."""
        start = time.perf_counter()
        confirmation = None
        try:
            image = self.camera.capture()
            picture = save_picture(
                fit_square(image, self.devices["image_size"]), self.results)
            # Confirm the picture right away, while the models are working.
            confirmation = threading.Thread(
                target=self.play, args=(self.confirmations[press],))
            confirmation.start()

            look = {SHORT: self.find_objects, LONG: self.describe_scene,
                    DOUBLE: self.check_way}[press]
            text, report = look(image, picture.name)

            speech = picture.with_suffix(".wav")
            speech_ms = self.say(text, speech)
            total_ms = (time.perf_counter() - start) * 1000
            report += f"Speech: {speech_ms:.0f} ms\nPicture to speech: {total_ms:.0f} ms\n"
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
        config = load_config(args.config)
        glasses = Glasses(config)
        button = create_button(glasses.devices, config["long_press_seconds"],
                               config["double_press_seconds"])
        glasses.announce_ready()
        print("Ready.", flush=True)
        while press := button.wait_for_press():
            glasses.handle_press(press)
            button.wait_for_release()
    except (DeviceError, OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Cannot start: {error}")
    except KeyboardInterrupt:
        print()
    finally:
        if button:
            button.close()
        if glasses:
            glasses.close()


if __name__ == "__main__":
    main()
