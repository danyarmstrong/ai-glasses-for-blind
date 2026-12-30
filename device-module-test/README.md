# AI Glasses: camera, button and speaker test

Press the button: a picture is saved as a 640x640 file and a short sound plays. If the
picture fails, a different, low sound plays. Object detection is not connected yet.

## Test on a PC (everything simulated)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py             # Enter = button press, q + Enter = quit
python -m unittest -v      # automatic tests
```

Pictures are saved in `captures/`. The simulated camera uses the photos in
`simulated_camera/`; the simulated speaker prints the name of the sound.

## Parts

| Part | Notes |
|---|---|
| Raspberry Pi 5, 4 GB | with active cooler |
| Power, 5 V 5 A USB-C | with 3 A the Pi limits all USB devices together to 0.6 A instead of 1.6 A |
| 1 MP USB endoscope camera | must be "UVC" (works without a driver), offer 1280x720 MJPG and be sharp from 30 cm to far away; many endoscope cameras are only sharp up to about 5 cm |
| Bluetooth speaker | the Pi 5 has Bluetooth built in |
| Push button | normally open, 2 wires |

## Wiring (switch the Pi off first)

Diagram with photos: `../hardware/index.html` or `../hardware/wiring-diagram.png`.

```
Push button            Raspberry Pi 5
  wire 1  ------------ pin 11 (GPIO 17)
  wire 2  ------------ pin 9  (ground)

USB camera  ---------- black USB 2.0 port
Speaker     ~~~~~~~~~~ Bluetooth
```

No resistor is needed. Never connect the button to a 5 V pin, this can destroy the Pi.

## Setup on the Raspberry Pi 5 (not tested on a real Pi yet)

```bash
sudo apt install python3-gpiozero python3-lgpio v4l-utils
python3 -m venv --system-site-packages .venv   # lets Python see the button library
source .venv/bin/activate
pip install -r requirements.txt
```

Then change one part at a time in `config.yaml` and run `python main.py` after each:

1. `camera: usb`. List the supported sizes with `v4l2-ctl --list-formats-ext`.
2. `button: gpio`. Stop the program with Ctrl+C.
3. `speaker: system`. Pair the speaker first:

```bash
bluetoothctl
  scan on              # wait until the speaker appears, note its address
  pair  XX:XX:XX:XX:XX:XX
  trust XX:XX:XX:XX:XX:XX      # reconnects by itself later
  connect XX:XX:XX:XX:XX:XX
  quit
pw-play sounds/ok.wav
```

Many Bluetooth speakers switch off when idle or cut off the start of a sound.
