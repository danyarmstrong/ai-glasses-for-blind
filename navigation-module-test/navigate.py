"""Tell what is in the way ahead, left and right for every image of a folder.

Usage: python navigate.py [--config config.yaml]
"""

import argparse
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import ncnn
import numpy as np
import yaml
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "yolo-module-test"))

from detect import IMAGE_EXTENSIONS, model_file, spoken_distance
from light import NcnnModel, estimate_depth, resize

DIRECTIONS = ("ahead", "left", "right")

# Surfaces to walk on. They are never called safe, only "no obstacle seen".
GROUND = {"floor", "sidewalk", "path", "rug", "grass", "earth", "field", "sand",
          "dirt track", "land", "pier", "bridge"}
# Surfaces that need a warning, by the word that is spoken.
WARNINGS = {"stairs": {"stairs", "stairway", "step"},
            "escalator": {"escalator"},
            "road": {"road", "runway"},
            "water": {"water", "sea", "river", "lake", "swimming pool", "waterfall"}}
NOT_THINGS = {"sky", "ceiling"}
# Clearer words for some names of the model.
SPOKEN = {"windowpane": "window", "screen door": "door", "signboard": "sign",
          "television receiver": "TV", "crt screen": "screen", "ashcan": "trash can",
          "minibike": "motorcycle", "chest of drawers": "drawers", "bannister": "railing",
          "armchair": "chair", "swivel chair": "chair", "seat": "chair",
          "coffee table": "table", "house": "building", "skyscraper": "building",
          "base": "object", "case": "object", "plaything": "toy", "sconce": "lamp",
          "trade name": "sign", "apparel": "clothes", "palm": "tree", "hovel": "building"}

# The scene model divides the picture into cells of 8x8 pixels. Fewer cells than
# this are treated as a mistake of the model.
MIN_CELLS = 8
# "No obstacle seen" needs at least this many cells of ground in view.
MIN_GROUND_CELLS = 40
# Missing stairs is worse than a false warning, so a cell counts as stairs from this
# probability on, even if something else is more likely.
STAIRS_SUSPICION = 0.2
# Things this many meters above the camera pass over the wearer's head.
HEAD_ROOM = 0.3


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")

    numbers = {"distance_scale": 100, "camera_view": 170, "path_width": 10,
               "side_width": 10, "max_distance": 100}  # name: largest allowed value
    whole = ("scene_image_size", "depth_image_size", "cpu_threads")
    paths = ("input_folder", "output_folder", "scene_model", "depth_model")
    missing = [key for key in (*paths, *whole, *numbers, "save_pictures") if key not in config]
    if missing:
        raise ValueError(f"missing settings: {', '.join(missing)}")
    for key in whole:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a whole number of 1 or more")
    for key, largest in numbers.items():
        if type(config[key]) not in (int, float) or not 0 < config[key] <= largest:
            raise ValueError(f"{key} must be a number above 0, at most {largest}")
    if type(config["save_pictures"]) is not bool:
        raise ValueError("save_pictures must be true or false")

    base = Path(path).resolve().parent
    for key in paths:
        config[key] = base / Path(str(config[key])).expanduser()
    return config


class SceneModel(NcnnModel):
    """Names the kind of surface or thing for every cell of the picture."""

    def __init__(self, folder, threads):
        # The last layer only enlarges the result to 150 full-size pictures, which
        # takes much time and memory, so read the input of that layer instead.
        last = (folder / "model.ncnn.param").read_text().strip().splitlines()[-1].split()
        if last[0] != "Interp":
            raise ValueError(f"{folder.name} has an unknown structure")
        self.output = last[4]
        super().__init__(folder, threads)

    def run(self, rgb):
        data = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255
        with self.net.create_extractor() as extractor:
            extractor.input(self.net.input_names()[0], ncnn.Mat(data))
            code, output = extractor.extract(self.output)
            if code:
                raise RuntimeError(f"model failed with code {code}")
            return np.array(output)

    def label(self, rgb):
        """Return (class numbers, x, y): a grid, and the 0-1 positions of its cells."""
        height, width = rgb.shape[:2]
        # Scale to fit and fill the rest with gray, nothing is stretched.
        scale = min(self.size / height, self.size / width)
        w, h = max(round(width * scale), 1), max(round(height * scale), 1)
        left, top = round((self.size - w) / 2 - 0.1), round((self.size - h) / 2 - 0.1)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + h, left:left + w] = resize(rgb, w, h)
        scores = self.run(canvas)
        labels = scores.argmax(axis=0)
        stairs = [i for i, name in self.names.items()
                  if name in WARNINGS["stairs"] | WARNINGS["escalator"]]
        chances = np.exp(scores - scores.max(axis=0))
        suspected = chances[stairs].sum(axis=0) / chances.sum(axis=0) >= STAIRS_SUSPICION
        labels[suspected] = np.array(stairs)[scores[stairs].argmax(axis=0)][suspected]

        rows, columns = labels.shape
        x = ((np.arange(columns) + 0.5) * self.size / columns - left) / w
        y = ((np.arange(rows) + 0.5) * self.size / rows - top) / h
        inside_x, inside_y = (x > 0) & (x < 1), (y > 0) & (y < 1)
        return labels[inside_y][:, inside_x], x[inside_x], y[inside_y]


def load_models(config):
    """Return (scene model, distance model). Raises ValueError if not converted."""
    try:
        scene = model_file(config["scene_model"], config["scene_image_size"], "ncnn")
        depth = model_file(config["depth_model"], config["depth_image_size"], "ncnn")
    except ValueError as error:
        raise ValueError(f"{error} (see README.md)") from None
    return SceneModel(scene, config["cpu_threads"]), NcnnModel(depth, config["cpu_threads"])


def locate(depth, x, y, picture_size, config):
    """Return meters (to the right, below the camera) for every cell.

    Assumes that the camera looks straight ahead, not up or down.
    """
    width, height = picture_size
    focal = 0.5 / math.tan(math.radians(config["camera_view"]) / 2)  # in picture widths
    right = (x[None, :] - 0.5) / focal * depth
    below = (y[:, None] - 0.5) * height / width / focal * depth
    return right, below


def nearest(cells, depth):
    """Distance of a thing: near its closest point, but not a single odd cell."""
    return float(np.quantile(depth[cells], 0.1))


def judge(names, depth, right, below, config):
    """Find out what is in each direction.

    names: grid of spoken names; depth, right, below: grids in meters.
    Returns (ways, warnings, cells):
    ways: {direction: (name, meters)}, "" for no obstacle, None if it cannot be judged.
    warnings: [(name, directions, meters)], nearest first.
    cells: grids of the reported "ground", "warning" and "obstacle" cells.
    """
    path, side = config["path_width"] / 2, config["side_width"]
    where = {"ahead": abs(right) <= path,
             "left": (right < -path) & (right >= -path - side),
             "right": (right > path) & (right <= path + side)}
    near = (depth <= config["max_distance"]) & (below > -HEAD_ROOM)
    ground = np.isin(names, list(GROUND)) & near
    warning = np.isin(names, list(WARNINGS)) & near
    thing = near & ~ground & ~warning & ~np.isin(names, list(NOT_THINGS))

    ways, found = {}, {}
    for direction, area in where.items():
        obstacles = []
        for name in np.unique(names[thing & area]):
            cells = thing & area & (names == name)
            if cells.sum() >= MIN_CELLS:
                obstacles.append((nearest(cells, depth), str(name)))
        if obstacles:
            meters, name = min(obstacles)
            ways[direction] = (name, meters)
        else:
            # Without any ground in view "no obstacle" would be a guess.
            seen = (ground & area).sum() >= MIN_GROUND_CELLS
            ways[direction] = "" if seen else None
        for name in WARNINGS:
            cells = warning & area & (names == name)
            if cells.sum() >= MIN_CELLS:
                found.setdefault(name, {})[direction] = nearest(cells, depth)

    warnings = sorted(((name, tuple(places), min(places.values()))
                       for name, places in found.items()), key=lambda entry: entry[2])
    shown = where["ahead"] | where["left"] | where["right"]
    return ways, warnings, {"ground": ground, "warning": warning & shown,
                            "obstacle": thing & shown}


def guide(models, image, config):
    """Return (ways, warnings, cells, milliseconds per model), see judge()."""
    scene_model, depth_model = models
    rgb = np.asarray(image)
    start = time.perf_counter()
    labels, x, y = scene_model.label(rgb)
    middle = time.perf_counter()
    # One distance per cell, taken at its center.
    depth = estimate_depth(depth_model, rgb)
    depth = depth[(y * depth.shape[0]).astype(int)][:, (x * depth.shape[1]).astype(int)]
    depth = depth * config["distance_scale"]
    end = time.perf_counter()

    spoken = dict(SPOKEN)
    for word, group in WARNINGS.items():
        spoken.update(dict.fromkeys(group, word))
    table = np.array([spoken.get(scene_model.names[i], scene_model.names[i])
                      for i in range(len(scene_model.names))])
    right, below = locate(depth, x, y, image.size, config)
    ways, warnings, cells = judge(table[labels], depth, right, below, config)
    times = {config["scene_model"].stem: (middle - start) * 1000,
             config["depth_model"].stem: (end - middle) * 1000}
    return ways, warnings, cells, times


def describe(ways, warnings):
    """Build the text for speech, the most important part first."""
    parts = []
    for name, directions, meters in warnings:
        places = [d if d == "ahead" else f"on the {d}" for d in directions]
        if len(places) == 3:
            places = ["ahead and on both sides"]
        parts.append(f"Warning: {name} {' and '.join(places)}, "
                     f"{spoken_distance(meters, meters, short=True)}.")
    if all(way is None for way in ways.values()):
        parts.append("Cannot see the ground. Look down a little and try again.")
        return " ".join(parts)
    for direction in DIRECTIONS:
        way = ways[direction]
        if way:
            text = f"{way[0]}, {spoken_distance(way[1], way[1], short=True)}"
        else:
            text = "not sure" if way is None else "no obstacle seen"
            # The models overlook some stairs and all curbs, so never sound certain.
            if way == "" and direction == "ahead" and "stairs" not in [w[0] for w in warnings]:
                text += ", check for steps"
        parts.append(f"{direction.capitalize()}: {text}.")
    return " ".join(parts)


def draw(image, cells):
    """Return the picture with ground green, warnings red and obstacles orange."""
    picture = np.asarray(image).astype(np.float32)
    for kind, color in (("ground", (0, 200, 120)), ("warning", (235, 30, 30)),
                        ("obstacle", (255, 160, 0))):
        mask = cv2.resize(cells[kind].astype(np.uint8), image.size,
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        picture[mask] = picture[mask] * 0.5 + np.array(color) * 0.5
    return Image.fromarray(picture.astype(np.uint8))


def format_report(image_name, text, times):
    lines = [f"Image: {image_name}", f"Guide: {text}", "",
             f"Processing time (ncnn on {platform.machine()}):"]
    lines += [f"{name}: {ms:.0f} ms" for name, ms in times.items()]
    lines.append(f"Total: {sum(times.values()):.0f} ms")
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
        models = load_models(config)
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

        ways, warnings, cells, times = guide(models, image, config)
        text = describe(ways, warnings)
        # Keep the extension so photo.jpg and photo.png do not share a report.
        report = output_folder / f"{path.name}.txt"
        report.write_text(format_report(path.name, text, times), encoding="utf-8")
        if config["save_pictures"]:
            draw(image, cells).save(output_folder / f"{path.name}.guide.jpg", quality=90)
        print(f"{path.name}: {text}")

    print(f"\n{len(images) - failed} of {len(images)} images processed. "
          f"Results: {output_folder}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
