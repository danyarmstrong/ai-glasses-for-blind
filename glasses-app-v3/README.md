# AI Glasses: complete program, version 3

| Button | Does | Sound at the picture |
|---|---|---|
| Short press | speaks the nearest objects with position and distance (YOLO) | short tone |
| Long press (0.8 s) | describes the scene in sentences (vision language model) | "Describing the scene." |
| Double press | tells what is in the way ahead, left and right, and warns about stairs and roads | "Checking the way." |

**The guide overlooks some stairs and does not know curbs or holes. It can only add to a
white cane or guide dog, never replace them.**

The picture is taken as soon as the kind of press is certain: for a long press when it has
been held long enough (the spoken confirmation means you can let go), for a double press at
the second press, and for a short press 0.4 s after the release, because a second press
could still follow. If something fails, a low error sound plays. Presses while it is working or speaking are not queued.

It joins the five modules next to this folder, so keep the whole project together. It does
not need `glasses-app` (objects only) or `glasses-app-v2` (objects and scene).

| Module | Does | Settings |
|---|---|---|
| `yolo-module-test` | objects, distances, wording | `yolo-module-test/config.yaml` |
| `vlm-module-test` | scene description | `vlm-module-test/config.yaml` |
| `navigation-module-test` | what is in the way | `navigation-module-test/config.yaml` |
| `device-module-test` | camera, button, speaker | `device-module-test/config.yaml` |
| `tts-module-test` | speech | `tts-module-test/config.yaml` |

`long_press_seconds` and `double_press_seconds` are in the `config.yaml` of this folder.
`distance_scale` is taken from `yolo-module-test` for the guide too. Set `camera_view` in
`navigation-module-test/config.yaml` to the field of view of your camera.

## Setup (PC or Raspberry Pi 5)

Run these in this folder. On the Pi, first follow "Setup on the Raspberry Pi 5" in
`device-module-test/README.md` and create the environment with `--system-site-packages`.
Install Ollama from https://ollama.com/download.

```bash
ollama pull qwen3.5:0.8b
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python ../yolo-module-test/export_models.py
python ../navigation-module-test/export_models.py
python -m piper_tts.download_voices --download-dir ../tts-module-test/voices en_US-ljspeech-medium
```

On a small device, `pip install -r requirements-device.txt` replaces both `pip install`
commands. It needs `model_format: light` and models converted on a PC, see
`yolo-module-test/README.md`.

The last three commands are only needed if the models and the voice are not there yet.

## Run

```bash
python glasses.py          # simulated: Enter = short, l + Enter = long, d + Enter = double press, q + Enter = quit
python -m unittest -v      # automatic tests, need Ollama
```

Switch from simulated to real devices one at a time in `device-module-test/config.yaml`.

Each press saves a picture (640x640), a text file with processing times and a speech file
in `results/`; the guide adds a picture with its result drawn on it. Nothing is deleted automatically, and the pictures can show people, so
empty the folder from time to time.

## Notes

- The scene model stays in memory while the program runs and is unloaded when it ends.
- Without Ollama or its model the program still starts and says so; short presses work.
- The guide judges one picture per press. It is not made for continuous guiding.
- The scene description can be wrong in confident words, see `vlm-module-test/README.md`.
- Not tested on a real Raspberry Pi yet.
- This is a prototype, not a safety or navigation aid.
