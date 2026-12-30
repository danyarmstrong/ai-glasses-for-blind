# AI Glasses: vision language model (VLM) test

Describes every image in a folder in one or two sentences and writes one readable text
file per image. An alternative to `yolo-module-test`, using the same images by default.

It uses Qwen3.5 0.8B through [Ollama](https://ollama.com). No internet is needed after
setup, and images stay on the device.

## Setup (PC or Raspberry Pi 5, 64-bit)

Install Ollama (https://ollama.com/download), then:

```bash
ollama pull qwen3.5:0.8b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run `python describe.py`, or `python describe.py --config other.yaml`, and read the
results in `output/`, for example `output/kitchen.jpg.txt`. Existing results for the same
image are overwritten.

## Settings (`config.yaml`)

| Setting | Meaning |
|---|---|
| `input_folder` | Folder with images (subfolders are not scanned) |
| `output_folder` | Folder for text results |
| `model` | Ollama model; it must be able to read images |
| `ollama_url` | Address of the Ollama server; images are sent there |
| `prompt` | What the model is asked about every image |
| `image_size` | Longest side of the image given to the model (384) |
| `max_tokens` | Upper limit for the length of a description (80) |
| `cpu_threads` | Processor threads used by the model (4) |
| `timeout` | Seconds before giving up on an image (180) |
| `keep_alive` | How long the model stays in memory after the last image (10m) |

## Compared with YOLO

| | YOLO | VLM |
|---|---|---|
| Result | list of objects with position and distance | sentences about the scene |
| Knows | 80 kinds of objects | almost anything: doors, stairs, signs, colors |
| Distances | estimated | none |
| Mistakes | misses or mislabels an object | can also invent objects, in confident words |

## Notes

- Seen in the sample images: `living_room.jpg` was given a green sofa that is not there,
  and the "don't walk" signal in `sidewalk_people.jpg` was not mentioned.
- Test a changed `prompt` on all images. Asking for "ahead, left, right" gave more
  positions, but turned the two cats into a person.
- "Reading image" is everything before the first word and grows with `image_size`.
  "Writing text" grows with the length of the description. Loading the model is not
  included. PC times (`x86_64`) do not predict Pi times (`aarch64`).
- `qwen3.5:2b` took about twice as long on the PC.
- This is a capability test, not a safety or navigation aid.
