"""Run the converted NCNN models with NumPy and OpenCV only.

Used for "model_format: light". Does the same work around the models as
Ultralytics, without needing PyTorch or Ultralytics on the device.
"""

import cv2
import ncnn
import numpy as np
import yaml

# Boxes of the same kind that overlap more than this are one object.
# The same value as in Ultralytics.
MAX_OVERLAP = 0.5


class NcnnModel:
    def __init__(self, folder, threads):
        info = yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))
        self.names, self.size = info["names"], info["imgsz"][0]
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        if (self.net.load_param(str(folder / "model.ncnn.param"))
                or self.net.load_model(str(folder / "model.ncnn.bin"))):
            raise ValueError(f"cannot load {folder.name}, run: python export_models.py")
        # The first run is always slow.
        self.run(np.zeros((self.size, self.size, 3), np.uint8))

    def run(self, rgb):
        """Run on a picture that already has the model's input size."""
        data = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255
        with self.net.create_extractor() as extractor:
            extractor.input(self.net.input_names()[0], ncnn.Mat(data))
            code, output = extractor.extract(self.net.output_names()[0])
            if code:
                raise RuntimeError(f"model failed with code {code}")
            return np.array(output)


def resize(rgb, width, height):
    if rgb.shape[:2] == (height, width):
        return rgb
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)


def overlap(box, others):
    """Shared area divided by total area, for one box against several."""
    sides = np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    shared = sides.clip(0).prod(axis=1)
    total = (box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(axis=1) - shared
    return shared / np.maximum(total, 1e-9)


def find_objects(model, rgb, min_confidence):
    """Return [(name, confidence, (x1, y1, x2, y2))] in pixels, most confident first."""
    height, width = rgb.shape[:2]
    # Scale to fit and fill the rest with gray, nothing is stretched.
    scale = min(model.size / height, model.size / width)
    w, h = max(round(width * scale), 1), max(round(height * scale), 1)
    left, top = round((model.size - w) / 2 - 0.1), round((model.size - h) / 2 - 0.1)
    canvas = np.full((model.size, model.size, 3), 114, np.uint8)
    canvas[top:top + h, left:left + w] = resize(rgb, w, h)

    # One column per candidate: center x, center y, width, height, class scores.
    output = model.run(canvas)
    output = output[:, output[4:].max(axis=0) > min_confidence]
    kinds, scores = output[4:].argmax(axis=0), output[4:].max(axis=0)
    centers, sizes = output[:2].T, output[2:4].T
    boxes = np.hstack([centers - sizes / 2, centers + sizes / 2])

    objects = []
    remaining = np.argsort(-scores, kind="stable")
    while len(remaining):
        best, remaining = remaining[0], remaining[1:]
        x1, y1, x2, y2 = boxes[best].tolist()
        objects.append((model.names[int(kinds[best])], float(scores[best]), (
            min(max((x1 - left) * width / w, 0), width),
            min(max((y1 - top) * height / h, 0), height),
            min(max((x2 - left) * width / w, 0), width),
            min(max((y2 - top) * height / h, 0), height))))
        duplicate = ((kinds[remaining] == kinds[best])
                     & (overlap(boxes[best], boxes[remaining]) > MAX_OVERLAP))
        remaining = remaining[~duplicate]
    return objects


def estimate_depth(model, rgb):
    """Return the distance in meters for every pixel of the picture."""
    height, width = rgb.shape[:2]
    # Unlike detection, this model takes the picture stretched to a square.
    depth = np.squeeze(model.run(resize(rgb, model.size, model.size)))
    if depth.shape == (height, width):
        return depth
    # Enlarge so that the outer pixels stay on the edges, as the model was trained.
    x = np.linspace(0, depth.shape[1] - 1, width, dtype=np.float32)
    y = np.linspace(0, depth.shape[0] - 1, height, dtype=np.float32)
    return cv2.remap(depth, *np.meshgrid(x, y), cv2.INTER_LINEAR)
