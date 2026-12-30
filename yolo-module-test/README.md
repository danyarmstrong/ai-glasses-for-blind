# AI Glasses: YOLO26n detection test

Runs YOLO26n on every image in a folder and writes one readable text file per image.

The target device is a Raspberry Pi 5 (4-8 GB). The same code and the same converted
models run on a PC, so everything except speed can be tested there first.

## Setup (PC or Raspberry Pi 5)

On the Pi, use the 64-bit Raspberry Pi OS.

```bash
python3 -m venv .venv
source .venv/bin/activate
# CPU-only PyTorch, avoids large GPU packages
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python export_models.py
```

`export_models.py` converts both models to NCNN. Instead of running it on the Pi you can
copy the two `*_ncnn_model` folders from the PC.

### Small device, without PyTorch and Ultralytics

Convert the models on a PC as above and copy the two `*_ncnn_model` folders into this
folder on the device. There, only run `pip install -r requirements-device.txt` and set
`model_format: light` in `config.yaml`.

## Run

1. Put images in `input/` (jpg, png, bmp, webp, tiff; subfolders are not scanned).
2. Run `python detect.py`, or `python detect.py --config other.yaml`.
3. Read the results in `output/`, for example `output/kitchen.jpg.txt`.

Existing results for the same image are overwritten.

## Settings (`config.yaml`)

| Setting | Meaning |
|---|---|
| `input_folder` | Folder with images |
| `output_folder` | Folder for text results |
| `max_objects` | Maximum entries per image, nearest first ("two people" is one entry) |
| `confidence_threshold` | Minimum confidence, 0 to 1 |
| `model` | YOLO weights file |
| `model_format` | `ncnn` (Raspberry Pi 5), `light` (same models, without PyTorch and Ultralytics) or `pytorch` (original models) |
| `image_size` | Model input size (640) |
| `depth_model` | Distance model; `""` turns distances off |
| `depth_image_size` | Distance model input size (640) |
| `distance_scale` | Camera correction: real distance / reported distance |
| `cpu_threads` | Processor threads used by the models (4) |
| `wording` | `short` ("Chair, bottom left, 2 meters.") or `full` sentences |

## Notes

- Position is where the object's center falls in a grid of 7 columns (leftmost, left,
  left-center, center, right-center, right, rightmost) and 5 rows (top, upper, middle,
  lower, bottom).
  Edit `COLUMNS` and `ROWS` in `detect.py` to change the zones.
- Objects of the same kind in the same position are combined, with a distance range if
  they differ: "two people in the left middle about 4 to 5 meters distance".
- With distances turned off, entries are ordered by confidence.
- Distances are estimates from a single photo, rounded to 0.5 m up to 3 m and to 1 m
  beyond. Measure a few real distances with your camera and set `distance_scale`.
  Redo this if you change `depth_image_size`, because it shifts the distances.
- "Processing time" covers each model's resizing, inference and postprocessing, not
  loading the models or reading the image file. Other programs running at the same
  time make it longer. PC times (`x86_64`) do not predict Pi times (`aarch64`).
- After changing a model or an image size, run `export_models.py` again.
- The model knows only the 80 COCO classes. Doors, stairs, curbs and poles are not
  among them.
- This is a capability test, not a safety or navigation aid.
