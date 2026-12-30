# AI Glasses: complete program

Press the button: a picture is taken, a short sound confirms it, objects are detected and
the description is spoken. If something fails, a low error sound plays.

It joins the three modules next to this folder, so keep the whole project together:

| Module | Does | Settings |
|---|---|---|
| `yolo-module-test` | objects, distances, wording | `yolo-module-test/config.yaml` |
| `device-module-test` | camera, button, speaker | `device-module-test/config.yaml` |
| `tts-module-test` | speech | `tts-module-test/config.yaml` |

Useful settings: `max_objects` (detection) and `speed` (speech) decide how long the wearer
has to listen.

## Setup (PC or Raspberry Pi 5)

Run these in this folder. On the Pi, first follow "Setup on the Raspberry Pi 5" in
`device-module-test/README.md` and create the environment with `--system-site-packages`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python ../yolo-module-test/export_models.py
python -m piper_tts.download_voices --download-dir ../tts-module-test/voices en_US-ljspeech-medium
```

On a small device, `pip install -r requirements-device.txt` replaces both `pip install`
commands. It needs `model_format: light` and models converted on a PC, see
`yolo-module-test/README.md`.

The last two commands are only needed if the models and the voice are not there yet.

## Run

```bash
python glasses.py          # simulated: Enter = button press, q + Enter = quit
python -m unittest -v      # automatic tests
```

Switch from simulated to real devices one at a time in `device-module-test/config.yaml`.

Each press saves a picture (640x640), a text file with processing times and a speech file
in `results/`. Nothing is deleted automatically, and the pictures can show people, so
empty the folder from time to time.

This is a prototype, not a safety or navigation aid.
