![A man wearing camera glasses and holding a white cane. Text: Press once. Hear where things are. AI glasses for blind people. No internet. No cloud.](assets/banner.jpg)

# AI Glasses for Blind People

**One button on the frame. One short spoken answer. Everything runs on the device.**

You walk into a café and want to sit down. Where is a chair? How far away is it?
A white cane tells you about the next step. It cannot tell you about the room.

We are building glasses that can.

![Animated demo. Press once: the software names people and a bus with their distances. Hold: it describes a subway station in words. Press twice: it warns about stairs ahead.](assets/demo.gif)

<sub>Real output of the software in this repository, shortened where you see "…". Hear it: [the voice warning about the stairs](assets/double-press.wav) (11 seconds).</sub>

## Three questions, one button

| Press | The question | The answer |
|---|---|---|
| ● **once** | What is near me? | Objects with position and distance, nearest first |
| ▬ **hold** | What does this place look like? | The scene in one or two sentences |
| ●● **twice** | What is in my way? | Obstacles ahead, left and right, with warnings for stairs and roads |

No phone in the hand that holds the cane. No menu. No wake word.

## Why now

- **43 million people are blind**, by the 2020 estimate of the [IAPB Vision Atlas](https://www.iapb.org/learn/vision-atlas/).
- **More than half of 289 blind people surveyed fall at least once a year.** A cane does not
  detect obstacles at upper-body height ([study](https://ijdesign.org/index.php/IJDesign/article/view/1209/559)).
- **The AI finally fits.** Finding objects, measuring distance and speaking used to need a
  server. Our models for that are small enough to aim at a computer that fits in a pocket.
- **The market is moving.** Several companies in China launched or updated glasses for blind
  users in 2026. One of them
  [gave up its network-only design](https://www.chinanews.com.cn/cj/2026/08-17/10679007.shtml)
  after recognition stuttered in elevators and underpasses. We start offline.

## Why offline matters

| | |
|---|---|
| **Works underground** | Metro stations, elevators, hospitals and remote roads need no signal |
| **Private** | Pictures are processed on the device and not sent anywhere |
| **No running cost** | No server bill per user and no data plan for the wearer |

## How it sees

![Three pictures of a bus station: the photo, the same photo with people and a bus marked, and a distance map in which near things are bright](assets/how-it-sees.jpg)

```mermaid
flowchart LR
    B([Button]) --> C[Camera<br/>one picture]
    C -->|once| O[YOLO26n<br/>objects]
    C -->|hold| V[Qwen3.5 0.8B<br/>scene in words]
    C -->|twice| W[YOLO26n-sem<br/>ground, stairs, obstacles]
    O --> D[YOLO26n-depth<br/>distance]
    W --> D
    D --> T[Short sentence]
    V --> T
    T --> S([Piper voice<br/>speaker])
```

## Where we are

| | Status |
|---|---|
| Software with all three modes | ✅ Works on a PC with a simulated camera, button and speaker |
| Speed | ✅ Usually 1 to 2 seconds for one or two presses and 4 to 15 seconds for holding, on a PC without a graphics card |
| Raspberry Pi 5 | ⏳ Code is written, not yet measured on a real device |
| Wearable prototype | ⏳ Next step, planned with about $211 to $270 in parts |
| Trial with blind participants | ⏳ After the prototype, in a supervised room |
| Own electronics, sign reading, reliable stairs and curbs | 🔭 Later |

<img src="assets/prototype-concept.jpg" width="420" alt="Concept of camera glasses connected to a small pocket computer">

<sub>Concept image of the prototype: light glasses, with computer and battery in the pocket.</sub>

### What it cannot do yet

We would rather tell you than let you find out:

- **It misses some stairs and does not know curbs or holes.** Of four photos looking down a
  staircase, it warned clearly on two, partly on one, and missed one.
- Distances are estimates from a single picture and have not been checked with a tape measure.
- The scene description sometimes states a wrong detail with confidence.
- No blind person has tested it yet. That is the most important step ahead of us.

> [!WARNING]
> This is a research prototype, not a medical, navigation or safety device. It can only add
> to a white cane or guide dog, never replace them.

## Try it in simulation

You need Linux, Python (tested with 3.12) and [Ollama](https://ollama.com/download). No glasses
needed: sample photos stand in for the camera. After cloning this repository:

```bash
cd glasses-app-v3
ollama pull qwen3.5:0.8b
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python ../yolo-module-test/export_models.py
python ../navigation-module-test/export_models.py
python -m piper_tts.download_voices --download-dir ../tts-module-test/voices en_US-ljspeech-medium
python glasses.py
```

Press Enter for one press, `l` + Enter to hold and `d` + Enter for two presses. The spoken
answers are saved as sound files in `results/`.

## What is inside

| Folder | Contents |
|---|---|
| [`glasses-app-v3`](glasses-app-v3) | The complete program with all three modes |
| [`yolo-module-test`](yolo-module-test) | Objects and distances |
| [`vlm-module-test`](vlm-module-test) | Scene description |
| [`navigation-module-test`](navigation-module-test) | What is in the way |
| [`tts-module-test`](tts-module-test) | Voice |
| [`device-module-test`](device-module-test) | Camera, button and speaker |
| [`hardware`](hardware) | Wiring with photos |
| [`glasses-app`](glasses-app), [`glasses-app-v2`](glasses-app-v2) | Earlier versions |

Every module runs on its own, so you can test or improve one part without the others.

## Be part of it

- ⭐ **Star or watch this repository** to see the first wearable prototype come to life.
- 🦯 **You are blind or have low vision?** Your opinion counts most. Which answer would help
  you today? [Tell us](../../issues).
- 🛠️ **You build things?** The most valuable help right now: reliable detection of stairs and
  curbs, measurements on a Raspberry Pi 5, and a small camera that is sharp from 30 cm on.
  [Write to us](mailto:dany.armstrong90@gmail.com) first, because the code is not open source.
- 🤝 **You invest in or work with assistive technology?** The software runs. What is missing is
  the hardware, a trial with blind participants and a partner for the way to a product.
  Write to **[dany.armstrong90@gmail.com](mailto:dany.armstrong90@gmail.com)**.

## Licenses and credits

**Copyright © 2026 Dany Armstrong. All rights reserved.** You are welcome to read the code here.
To use, change or share it, [ask for permission](mailto:dany.armstrong90@gmail.com) first. Details and
exceptions are in [LICENSE](LICENSE).

The AI parts have their own licenses, among them YOLO by
[Ultralytics](https://www.ultralytics.com/license) (AGPL-3.0 or a commercial license) and
[Piper](https://github.com/OHF-Voice/piper1-gpl) (GPL-3.0). A closed commercial product
needs a commercial license or a replacement for them.

Photos on this page, cropped and marked by our software:
[bus station](https://commons.wikimedia.org/wiki/File:32_bus_and_crosswalk_at_Forest_Hills_lower_busway.jpg)
by 4300streetcar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
[metro stairs](https://commons.wikimedia.org/wiki/File:Jules_and_Gabriel_walking_down_the_Metro_station_Avenida_stairs,_Avenida_da_Liberdade,_Lisbon,_Portugal_julesvernex2.jpg)
by Jules Verne Times Two, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The demo animation is shared under CC BY-SA 4.0. The portrait and the prototype are concept
images.
