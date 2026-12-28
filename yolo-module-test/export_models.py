"""Convert the models named in the config to NCNN, the fast format for Raspberry Pi 5.

Run once, and again after changing a model or its image size. The resulting
*_ncnn_model folders work on both PC and Raspberry Pi, so they can be copied.

Usage: python export_models.py [--config config.yaml]
"""

import argparse
import os
import sys
from pathlib import Path

# The converter stalls on a busy computer when it uses every core. This has to
# be set before PyTorch is imported.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import yaml

from detect import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Config error: {error}")

    from ultralytics import YOLO

    models = [(config["model"], config["image_size"])]
    if config["depth_model"]:
        models.append((config["depth_model"], config["depth_image_size"]))
    for weights, size in models:
        # quantize=16 stores FP16 weights: half the size.
        folder = YOLO(str(weights)).export(format="ncnn", imgsz=size, quantize=16)
        print(f"Created {folder}")


if __name__ == "__main__":
    main()
