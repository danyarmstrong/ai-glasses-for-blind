"""Describe every image of a folder with a vision language model (VLM).

Usage: python describe.py [--config config.yaml]
"""

import argparse
import base64
import http.client
import io
import json
import platform
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Room for the image, the prompt and the answer. Kept small to save memory.
CONTEXT_TOKENS = 4096


class ModelError(RuntimeError):
    """The model could not be loaded or did not answer."""


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")

    required = ("input_folder", "output_folder", "model", "ollama_url", "prompt",
                "image_size", "max_tokens", "cpu_threads", "timeout", "keep_alive")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing settings: {', '.join(missing)}")

    for key in ("image_size", "max_tokens", "cpu_threads", "timeout"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a whole number of 1 or more")
    for key in ("model", "ollama_url", "prompt"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a text")
    if not config["ollama_url"].startswith(("http://", "https://")):
        raise ValueError("ollama_url must start with http:// or https://")

    base = Path(path).resolve().parent
    for key in ("input_folder", "output_folder"):
        config[key] = base / Path(str(config[key])).expanduser()
    return config


def call_ollama(endpoint, data, config):
    request = urllib.request.Request(
        config["ollama_url"].rstrip("/") + endpoint,
        json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=config["timeout"]) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ModelError(f"{config['model']} not found, run: "
                             f"ollama pull {config['model']}") from None
        detail = error.read().decode(errors="replace").strip()
        raise ModelError(f"Ollama error {error.code}: {detail}") from None
    except TimeoutError:
        raise ModelError(f"no answer within {config['timeout']} seconds") from None
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise ModelError(f"cannot use Ollama at {config['ollama_url']}: {error}") from None


def ask(image, config):
    """Send one image with the prompt and return Ollama's complete answer."""
    small = image.copy()
    small.thumbnail((config["image_size"], config["image_size"]))
    data = io.BytesIO()
    small.save(data, "JPEG", quality=90)
    return call_ollama("/api/chat", {
        "model": config["model"],
        "messages": [{"role": "user", "content": config["prompt"],
                      "images": [base64.b64encode(data.getvalue()).decode()]}],
        "stream": False,
        "think": False,  # Thinking first would take far too long.
        "keep_alive": config["keep_alive"],
        "options": {
            "temperature": 0,  # The same image gives the same description.
            "presence_penalty": 0,
            "num_predict": config["max_tokens"],
            "num_ctx": CONTEXT_TOKENS,
            "num_thread": config["cpu_threads"],
        },
    }, config)


def load_model(config):
    """Check the model and load it by running it once on an empty image."""
    info = call_ollama("/api/show", {"model": config["model"]}, config)
    if "vision" not in info.get("capabilities", []):
        raise ModelError(f"{config['model']} cannot read images")
    ask(Image.new("RGB", (config["image_size"], config["image_size"])), config)


def clean(text, complete=True):
    """Make one line for speech. A cut-off last sentence is dropped if possible."""
    # Small models sometimes repeat their answer after a stray thinking mark.
    text = text.rsplit("</think>", 1)[-1]
    text = " ".join(text.replace("*", "").split())
    if not complete:
        sentences = re.match(r".*[.!?](?=\s|$)", text)
        text = sentences.group() if sentences else text
    return text or "No description."


def describe(image, config):
    """Return (description, milliseconds per step)."""
    start = time.perf_counter()
    answer = ask(image, config)
    total = (time.perf_counter() - start) * 1000
    text = clean(answer["message"]["content"], answer.get("done_reason") != "length")
    writing = answer.get("eval_duration", 0) / 1e6
    # Everything before the first word: resizing, looking at the image, the prompt.
    return text, {"reading image": total - writing, "writing text": writing}


def format_report(image_name, description, times, config):
    lines = [f"Image: {image_name}", f"Description: {description}", "",
             f"Processing time ({config['model']} on {platform.machine()}):"]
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
        load_model(config)
    except ModelError as error:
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

        try:
            description, times = describe(image, config)
        except ModelError as error:
            print(f"{path.name}: failed, {error}", file=sys.stderr)
            failed += 1
            continue
        # Keep the extension so photo.jpg and photo.png do not share a report.
        report = output_folder / f"{path.name}.txt"
        report.write_text(format_report(path.name, description, times, config),
                          encoding="utf-8")
        print(f"{path.name} ({sum(times.values()) / 1000:.1f} s): {description}", flush=True)

    print(f"\n{len(images) - failed} of {len(images)} images processed. "
          f"Results: {output_folder}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
