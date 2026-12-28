"""Turn every .txt file of a folder into a spoken .wav file. Works offline.

Usage: python speak.py [--config config.yaml]
"""

import argparse
import io
import json
import sys
import time
import wave
from pathlib import Path

import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config must contain 'key: value' settings")
    required = ("input_folder", "output_folder", "voice", "speed", "volume", "cpu_threads")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing settings: {', '.join(missing)}")

    if type(config["speed"]) not in (int, float) or not 0.5 <= config["speed"] <= 3:
        raise ValueError("speed must be between 0.5 and 3")
    if type(config["volume"]) not in (int, float) or not 0 <= config["volume"] <= 1:
        raise ValueError("volume must be between 0 and 1")
    if type(config["cpu_threads"]) is not int or config["cpu_threads"] < 1:
        raise ValueError("cpu_threads must be a whole number of 1 or more")

    base = Path(path).resolve().parent
    for key in ("input_folder", "output_folder", "voice"):
        config[key] = base / Path(str(config[key])).expanduser()
    for file in (config["voice"], Path(f"{config['voice']}.json")):
        if not file.is_file():
            raise ValueError(f"voice file not found: {file} (see README.md)")
    return config


def load_voice(path, cpu_threads):
    import onnxruntime
    from piper_tts import PiperVoice
    from piper_tts.config import PiperConfig

    # PiperVoice.load() cannot limit the threads, so create the voice directly.
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = cpu_threads
    session = onnxruntime.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"])
    settings = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    return PiperVoice(session=session, config=PiperConfig.from_dict(settings))


def synthesize(voice, text, speed, volume):
    """Return (WAV file content, length of the speech in seconds)."""
    from piper_tts import SynthesisConfig

    settings = SynthesisConfig(length_scale=voice.config.length_scale / speed, volume=volume)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        voice.synthesize_wav(text, wav, syn_config=settings)
        seconds = wav.getnframes() / wav.getframerate()
    return buffer.getvalue(), seconds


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
    files = sorted(p for p in input_folder.iterdir()
                   if p.is_file() and p.suffix.lower() == ".txt")
    if not files:
        sys.exit(f"No .txt files found in {input_folder}")

    voice = load_voice(config["voice"], config["cpu_threads"])
    synthesize(voice, "Ready.", 1, 1)  # the first run is slow, keep it out of the times
    output_folder.mkdir(parents=True, exist_ok=True)

    failed = 0
    for path in files:
        try:
            text = " ".join(path.read_text(encoding="utf-8-sig").split())
            if not text:
                raise ValueError("file is empty")
        except (OSError, ValueError) as error:
            print(f"{path.name}: skipped, {error}", file=sys.stderr)
            failed += 1
            continue
        start = time.perf_counter()
        sound, seconds = synthesize(voice, text, config["speed"], config["volume"])
        elapsed = (time.perf_counter() - start) * 1000
        (output_folder / f"{path.stem}.wav").write_bytes(sound)
        print(f"{path.stem}.wav: {seconds:.1f} s of speech, made in {elapsed:.0f} ms")

    print(f"\n{len(files) - failed} of {len(files)} files converted. Results: {output_folder}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
