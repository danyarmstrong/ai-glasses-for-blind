"""Detect objects in every image of a folder and describe each image in a text file.

Usage: python detect.py [--config config.yaml]
"""

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Equal-sized zones, from left to right and from top to bottom.
COLUMNS = ("leftmost", "left", "left-center", "center",
           "right-center", "right", "rightmost")
ROWS = ("top", "upper", "middle", "lower", "bottom")

NUMBERS = ("zero", "one", "two", "three", "four", "five",
           "six", "seven", "eight", "nine", "ten")
IRREGULAR_PLURALS = {"person": "people", "mouse": "mice", "knife": "knives",
                     "sheep": "sheep", "skis": "skis", "scissors": "scissors",
                     "broccoli": "broccoli"}


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")

    required = ("input_folder", "output_folder", "max_objects",
                "confidence_threshold", "model", "image_size",
                "depth_model", "depth_image_size", "distance_scale",
                "cpu_threads", "model_format", "wording")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing settings: {', '.join(missing)}")

    for key in ("max_objects", "image_size", "depth_image_size", "cpu_threads"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a whole number of 1 or more")
    threshold = config["confidence_threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    if config["model_format"] not in ("light", "ncnn", "pytorch"):
        raise ValueError("model_format must be light, ncnn or pytorch")
    if config["wording"] not in ("short", "full"):
        raise ValueError("wording must be short or full")
    scale = config["distance_scale"]
    if type(scale) not in (int, float) or not 0 < scale < float("inf"):
        raise ValueError("distance_scale must be a number above 0")

    base = Path(path).resolve().parent
    for key in ("input_folder", "output_folder", "model", "depth_model"):
        if key == "depth_model" and not config[key]:
            continue  # left empty: distance estimation is off
        config[key] = base / Path(str(config[key])).expanduser()
    return config


def ncnn_folder(weights):
    """Folder that export_models.py creates next to the .pt file."""
    return weights.with_name(f"{weights.stem}_ncnn_model")


def model_file(weights, image_size, model_format):
    """Return the path to load, checking that a converted model is usable."""
    if model_format == "pytorch":
        return weights
    folder = ncnn_folder(weights)
    try:
        metadata = yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{folder.name} not found, run: python export_models.py") from None
    # The input size of a converted model is fixed.
    if metadata["imgsz"] != [image_size, image_size]:
        raise ValueError(f"{folder.name} was made for size {metadata['imgsz'][0]}, not "
                         f"{image_size}, run: python export_models.py")
    return folder


def load_model(weights, task, image_size, config):
    """Load a model and run it once, because the first run is always slow."""
    if config["model_format"] == "light":
        from light import NcnnModel
        return NcnnModel(model_file(weights, image_size, "light"), config["cpu_threads"])

    import torch
    from ultralytics import YOLO
    from ultralytics.nn.backends import ncnn as ncnn_backend

    # NCNN fixes its thread count while loading, and ultralytics has no setting
    # for it, so replace the function it asks for the number of threads.
    ncnn_backend.cpu_threads = lambda *_: config["cpu_threads"]
    model = YOLO(str(model_file(weights, image_size, config["model_format"])), task=task)
    model.predict(Image.new("RGB", (640, 640)), imgsz=image_size, verbose=False)
    # PyTorch's count is reset by ultralytics during the first run, so set it now.
    torch.set_num_threads(config["cpu_threads"])
    return model


def zone(ratio, names):
    """Pick the name of the equal-sized zone that a 0-1 ratio falls into."""
    index = int(ratio * len(names))
    return names[max(0, min(index, len(names) - 1))]


def position(x_ratio, y_ratio, short=False):
    """Describe where an object's center is: 'in the center top' or 'top center'."""
    column, row = zone(x_ratio, COLUMNS), zone(y_ratio, ROWS)
    return f"{row} {column}" if short else f"in the {column} {row}"


def round_distance(meters):
    """Round to what the estimate supports: 0.5 m steps up to 3 m, then 1 m."""
    if meters < 3:
        return max(0.5, round(meters * 2) / 2)
    return round(meters)


def spoken_distance(nearest, farthest, short=False):
    """E.g. 'about 2 meters distance', or '4 to 5 meters' in short wording."""
    near, far = round_distance(nearest), round_distance(farthest)
    amount = f"{near:g}" if near == far else f"{near:g} to {far:g}"
    amount += " meter" if far <= 1 else " meters"
    return amount if short else f"about {amount} distance"


def object_distance(depth_map, box):
    """Median depth of the box's central half, which avoids most background."""
    x1, y1, x2, y2 = box
    margin_x, margin_y = (x2 - x1) / 4, (y2 - y1) / 4
    center = depth_map[int(y1 + margin_y):int(y2 - margin_y) + 1,
                       int(x1 + margin_x):int(x2 - margin_x) + 1]
    # The lower of the two middle values, as in PyTorch.
    return float(np.quantile(np.asarray(center), 0.5, method="lower"))


def count_name(name, count, short=False):
    """E.g. 'a person' ('person' in short wording) or 'two people'."""
    if count == 1:
        if short:
            return name
        return f"{'an' if name[0].lower() in 'aeiou' else 'a'} {name}"
    if name in IRREGULAR_PLURALS:
        plural = IRREGULAR_PLURALS[name]
    elif name.endswith(("s", "x", "ch", "sh")):
        plural = name + "es"
    else:
        plural = name + "s"
    return f"{NUMBERS[count] if count < len(NUMBERS) else count} {plural}"


def combine(detections, short=False):
    """Merge objects of the same kind and position, then order nearest first.

    Takes (name, position, meters or None, confidence) tuples and returns
    (counted name, place, highest confidence) tuples. Without distances the
    order is highest confidence first.
    """
    groups = {}
    for name, place, meters, confidence in detections:
        groups.setdefault((name, place), []).append((meters, confidence))

    entries = []
    for (name, place), members in groups.items():
        confidence = max(member[1] for member in members)
        order = -confidence
        if members[0][0] is not None:
            distances = [member[0] for member in members]
            order = min(distances)
            place += (", " if short else " ") + spoken_distance(
                min(distances), max(distances), short)
        entries.append((order, count_name(name, len(members), short), place, confidence))
    entries.sort(key=lambda entry: entry[0])
    return [entry[1:] for entry in entries]


def run_ultralytics(model, depth_model, image, config):
    """Return (objects, depth map or None, milliseconds per model that ran).

    Objects are (name, confidence, (x1, y1, x2, y2)) in pixels of the image.
    """
    result = model.predict(
        image,
        imgsz=config["image_size"],
        conf=config["confidence_threshold"],
        verbose=False,
    )[0]
    found = [(result.names[int(box.cls)], float(box.conf), box.xyxy[0].tolist())
             for box in result.boxes]
    # Resizing, inference and postprocessing, as measured by ultralytics.
    times = [sum(result.speed.values())]

    depth_map = None
    if depth_model and found:
        depth_result = depth_model.predict(
            image, imgsz=config["depth_image_size"], verbose=False)[0]
        depth_map = depth_result.depth.data
        times.append(sum(depth_result.speed.values()))
    return found, depth_map, times


def run_light(model, depth_model, image, config):
    """The same as run_ultralytics, without PyTorch and Ultralytics."""
    from light import estimate_depth, find_objects

    rgb = np.asarray(image)
    start = time.perf_counter()
    found = find_objects(model, rgb, config["confidence_threshold"])
    times = [(time.perf_counter() - start) * 1000]

    depth_map = None
    if depth_model and found:
        start = time.perf_counter()
        depth_map = estimate_depth(depth_model, rgb)
        times.append((time.perf_counter() - start) * 1000)
    return found, depth_map, times


def detect(model, depth_model, image, config):
    """Return (entries, times).

    entries: up to max_objects combined entries, see combine().
    times: milliseconds per model, None for a model that did not run.
    """
    run = run_light if config["model_format"] == "light" else run_ultralytics
    found, depth_map, measured = run(model, depth_model, image, config)
    times = {config["model"].stem: measured[0]}
    if depth_model:
        times[config["depth_model"].stem] = measured[1] if len(measured) > 1 else None

    short = config["wording"] == "short"
    detections = []
    for name, confidence, box in found:
        meters = None
        if depth_map is not None:
            meters = object_distance(depth_map, box) * config["distance_scale"]
        x1, y1, x2, y2 = box
        place = position((x1 + x2) / 2 / image.width, (y1 + y2) / 2 / image.height, short)
        detections.append((name, place, meters, confidence))
    # Limit last, so that a near object is never dropped for a distant one.
    return combine(detections, short)[:config["max_objects"]], times


def describe(objects, short=False):
    """Build the text for speech.

    Full:  'A chair in the left bottom about 2 meters distance, a cup in ...'
    Short: 'Chair, bottom left, 2 meters. Cup, ...'
    """
    if not objects:
        return "No objects detected."
    if short:
        return " ".join(f"{name[0].upper()}{name[1:]}, {place}." for name, place, _ in objects)
    text = ", ".join(f"{name} {place}" for name, place, _ in objects)
    return text[0].upper() + text[1:] + "."


def format_report(image_name, objects, times, config):
    description = describe(objects, config["wording"] == "short")
    lines = [f"Image: {image_name}", f"Description: {description}"]
    if objects:
        lines += ["", "Objects:"]
        lines += [f"{i}. {name} - {place} - {confidence:.0%} confidence"
                  for i, (name, place, confidence) in enumerate(objects, 1)]
    lines += ["", f"Processing time ({config['model_format']} on {platform.machine()}):"]
    lines += [f"{name}: " + ("not run (no objects)" if ms is None else f"{ms:.0f} ms")
              for name, ms in times.items()]
    lines.append(f"Total: {sum(ms or 0 for ms in times.values()):.0f} ms")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Config error: {error}")

    input_folder, output_folder = config["input_folder"], config["output_folder"]
    if not input_folder.is_dir():
        sys.exit(f"Input folder not found: {input_folder}")
    images = sorted(p for p in input_folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        sys.exit(f"No images found in {input_folder}")

    try:
        model = load_model(config["model"], "detect", config["image_size"], config)
        depth_model = None
        if config["depth_model"]:
            depth_model = load_model(config["depth_model"], "depth",
                                     config["depth_image_size"], config)
    except ValueError as error:
        sys.exit(f"Model error: {error}")
    output_folder.mkdir(parents=True, exist_ok=True)

    failed = 0
    for path in images:
        try:
            with Image.open(path) as source:
                # Phone and camera photos often store rotation as metadata.
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            print(f"{path.name}: skipped, cannot read image ({error})", file=sys.stderr)
            failed += 1
            continue

        objects, times = detect(model, depth_model, image, config)
        # Keep the extension so photo.jpg and photo.png do not share a report.
        report = output_folder / f"{path.name}.txt"
        report.write_text(format_report(path.name, objects, times, config), encoding="utf-8")
        print(f"{path.name}: {describe(objects, config['wording'] == 'short')}")

    print(f"\n{len(images) - failed} of {len(images)} images processed. "
          f"Results: {output_folder}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
