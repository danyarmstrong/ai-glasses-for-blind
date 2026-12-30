"""Convert the models to NCNN, the format used by navigate.py.

Needs Ultralytics, so run it with the environment of yolo-module-test. Run once,
and again after changing a model or its image size.

Usage: ../yolo-module-test/.venv/bin/python export_models.py [--config config.yaml]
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

from navigate import load_config, model_file


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(f"Config error: {error}")

    from ultralytics import YOLO

    for kind in ("scene", "depth"):
        weights, size = config[f"{kind}_model"], config[f"{kind}_image_size"]
        try:
            print(f"Already there: {model_file(weights, size, 'ncnn')}")
            continue
        except ValueError:
            pass
        # quantize=16 stores FP16 weights: half the size.
        folder = YOLO(str(weights)).export(format="ncnn", imgsz=size, quantize=16)
        print(f"Created {folder}")


if __name__ == "__main__":
    main()
