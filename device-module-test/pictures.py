"""Resizing and saving of captured pictures."""

from datetime import datetime

import cv2


def fit_square(image, size):
    """Scale to size x size, keeping the whole picture and filling with gray."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(image, (new_width, new_height), interpolation=method)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    return cv2.copyMakeBorder(image, top, size - new_height - top,
                              left, size - new_width - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def save_picture(image, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"capture_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {path}")
    return path
