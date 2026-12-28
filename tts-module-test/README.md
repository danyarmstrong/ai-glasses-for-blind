# AI Glasses: text to speech test

Turns every `.txt` file in `input/` into a spoken `.wav` file in `output/`, using
[Piper](https://github.com/OHF-Voice/piper1-gpl). No internet is needed after setup.

## Setup (PC or Raspberry Pi 5, 64-bit)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m piper_tts.download_voices --download-dir voices en_US-ljspeech-medium
```

## Run

```bash
python speak.py
```

`input/kitchen.txt` becomes `output/kitchen.wav`; an existing file is overwritten.
Settings are in `config.yaml`: folders, voice, speed, volume and processor threads.

## Other voices

`python -m piper_tts.download_voices` without a name lists all voices. Download one into
`voices/` and set `voice` in `config.yaml`. Names ending in `low` are faster to compute,
`high` ones slower.

## Notes

- The time to make the speech is measured without loading the voice. PC times do not
  predict Raspberry Pi times.
- Licenses: Piper is GPL-3.0. Each voice has its own license; the recordings behind
  `ljspeech` are public domain.
