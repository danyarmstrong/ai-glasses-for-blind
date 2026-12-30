# AI Glasses: navigation guide test

Tells for every image in a folder what is in the way ahead, on the left and on the right,
and writes one readable text file per image:

> Warning: road on the right, 2 meters. Ahead: bicycle, 1.5 meters. ...

**This is a capability test, not a safety device. It overlooks some stairs and does not
know curbs or holes. It can only add to a white cane or guide dog, never replace them.**

It uses YOLO26n-sem (ADE20K), which names the surface or thing at every point of the
picture, and the distance model of `yolo-module-test`. Keep both folders side by side.

## Setup (PC or Raspberry Pi 5, 64-bit)

Set up `yolo-module-test` first and convert its models there. Then, in this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
../yolo-module-test/.venv/bin/python export_models.py
```

Instead of running the last command on the Pi you can copy the `*_ncnn_model` folders of
both modules from the PC. PyTorch and Ultralytics are not needed on the device.

## Run

```bash
python navigate.py         # results in output/
python -m unittest -v      # automatic tests of the decisions
```

`output/` also gets each picture with the result drawn on it: ground green, warnings red,
obstacles orange. Existing results for the same image are overwritten.

## Settings (`config.yaml`)

| Setting | Meaning |
|---|---|
| `input_folder`, `output_folder` | Folders for images and results |
| `scene_model`, `scene_image_size` | Model for surfaces and things, and its input size |
| `depth_model`, `depth_image_size` | Distance model, and its input size |
| `distance_scale` | Camera correction, the same value as in `yolo-module-test` |
| `camera_view` | Horizontal field of view of the camera in degrees |
| `path_width`, `side_width` | Meters that count as "ahead", and beside it as "left" and "right" |
| `max_distance` | Nothing further away is reported (5 meters) |
| `save_pictures` | Also save the pictures with the result drawn on them |
| `cpu_threads` | Processor threads used by the models (4) |

## What it says

- **Warning**: stairs, escalator, road or water, nearest first.
- **Ahead / Left / Right**: the nearest obstacle up to `max_distance`, including things at
  head height such as branches.
- **no obstacle seen**: ground is in view and nothing was found on it. This does not mean
  that the way is safe, so "check for steps" is added ahead.
- **not sure**: not enough ground in view to judge.

## Notes

- Seen in the sample images: the stairs at home and in the metro are found and the garden
  stairs partly, but at the top of the concrete steps in `stairs_down_street.jpg` it says
  "no obstacle seen". Larger versions of the model (s and m) overlook them as well.
- It cannot tell whether stairs go up or down.
- Stairs are reported from a suspicion of 20% (`STAIRS_SUSPICION` in `navigate.py`).
- Left, right and height are calculated for a camera that looks straight ahead. A tilted
  head shifts them.
- It judges one picture. It is not made for continuous guiding while walking and does not
  know routes.
- Distances are estimates from a single photo. PC times do not predict Pi times.

## Photos

| Image | By | License |
|---|---|---|
| `bus_station.jpg` | [4300streetcar](https://commons.wikimedia.org/wiki/File:32_bus_and_crosswalk_at_Forest_Hills_lower_busway.jpg) | CC BY 4.0 |
| `corridor.jpg` | [Latte1703](https://commons.wikimedia.org/wiki/File:Corridor_Image.jpg) | CC BY-SA 4.0 |
| `covered_walkway.jpg` | [WrackAce](https://commons.wikimedia.org/wiki/File:Corridor_of_Laboratory_School.jpg) | CC BY-SA 4.0 |
| `crosswalk.jpg` | [GK tramrunner RU](https://commons.wikimedia.org/wiki/File:Crosswalk_in_Gerritse_Beach_area_of_Brookkyn.jpg) | CC BY-SA 4.0 |
| `hall_door.jpg` | [Antti Leppänen](https://commons.wikimedia.org/wiki/File:Corridor_Botanical_Museum_Helsinki_02.jpg) | CC BY 4.0 |
| `stairs_down_garden.jpg` | [Bjankuloski06](https://commons.wikimedia.org/wiki/File:Stairs_down_to_jetty,_The_Riverhead.jpg) | CC BY 4.0 |
| `stairs_down_home.jpg` | [Bjankuloski06](https://commons.wikimedia.org/wiki/File:Down_the_stairs,_Ewelme_Cottage.jpg) | CC BY 4.0 |
| `stairs_down_metro.jpg` | [Jules Verne Times Two](https://commons.wikimedia.org/wiki/File:Jules_and_Gabriel_walking_down_the_Metro_station_Avenida_stairs,_Avenida_da_Liberdade,_Lisbon,_Portugal_julesvernex2.jpg) | CC BY-SA 4.0 |
| `stairs_down_street.jpg` | [Martin Addison](https://commons.wikimedia.org/wiki/File:Stairs_down_to_Netherlands_Road_-_geograph.org.uk_-_1728794.jpg) | CC BY-SA 2.0 |

Reduced in size by Wikimedia Commons. The other images are copies from
`yolo-module-test`, see the credits in its README.
