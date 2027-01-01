# Ableton Live AI Automation Performer (OSC + VAE)
> **[Русская версия документации (README_RU.md)](README_RU.md)**

A three-stage machine learning pipeline that extracts parameter automation curves directly from Ableton Live project files (`.als`), trains a lightweight Variational Autoencoder (`FastKnobVAE`), and performs real-time generative automation in Ableton Live via **AbletonOSC** (32-bit float precision over UDP, bypassing 7-bit MIDI `0–127` stepping and manual MIDI mapping).

---

## Features

* **Direct `.als` XML Parsing (`extract_cc_osc.py`):**
  * Extracts automation curves directly from gzipped `.als` XML structures.
  * **Loop-Scoped Capture:** Optionally restricts extraction strictly to the arrangement `Loop` brace (`<LoopStart>` / `<LoopLength>`), discarding flat silence tails before and after the active section.
  * **Smart Filtering:** Filters out static/flat automation lines based on minimum breakpoint count and movement percentage, with an option to force-include parameters bound to `<KeyMidi>`.
  * **Two-Stage Workflow:** Generates the parameter slot map (`osc_map.json`) first and asks for confirmation before slicing and saving the training dataset (`scenes_osc.json`).
* **Fast Neural Training (`train_osc.py`):**
  * Downsamples 96 MIDI clock ticks per bar into 24 steps (16th-note resolution) for rapid training on CPU or GPU.
  * Built-in `NaN`/`Inf` sanitization, `logvar` clamping, and gradient clipping for numerical stability across large channel counts.
* **Real-Time OSC Performer & GUI (`play_osc_gui.py`):**
  * **Auto-Calibration via AbletonOSC:** Queries live track names, device lists, parameter names, `min`/`max` bounds, and `is_quantized` flags on startup. Automatically resolves Rack macros (`MacroControls.N` -> `Macro N+1`), preserves narrowed working ranges from `.als` (e.g., arpeggiator synced rates), and blocks `Device On` (index `0`) so instruments are never accidentally toggled off.
  * **Bar-Synced Playback:** Locks to Ableton's MIDI Clock (`24 PPQN` = `96 ticks` per `4/4` bar) with pattern mutation intervals adjustable from **1 to 64 bars**.
  * **Smooth & Stepped Modes:** Switch live between continuous intra-bar modulation (`48 Hz` tick updates with crossfaded bar transitions) and stepped parameter updates once every `N` bars.
  * **Live OSC Monitor:** Built-in real-time packet log, packets-per-second counter, per-track mute toggles, instant pattern mutation (`Space` / `1`), and 20-step undo history (`Z` / `2`).

---

## Prerequisites & Setup

### 1. Ableton Live + AbletonOSC
1. Install **[AbletonOSC](https://github.com)** into your Ableton User Library Remote Scripts folder:
   * **Windows:** `C:\Users\<Username>\Documents\Ableton\User Library\Remote Scripts\AbletonOSC`
   * **macOS:** `~/Music/Ableton/User Library/Remote Scripts/AbletonOSC`
2. Open Ableton Live -> **Settings / Preferences -> Link / Tempo / MIDI**.
3. Under **Control Surface**, select **AbletonOSC** (AbletonOSC listens on UDP port `11000` and replies on `11001`).

### 2. Virtual MIDI Clock Port (for Bar Synchronization)
The performer uses MIDI Clock solely as a sample-accurate bar/beat metronome:
1. Create a virtual MIDI port named **`Ableton_Clock_Out`** using **[loopMIDI](https://tobias-erichsen.de)** (Windows) or **IAC Driver** (macOS).
2. In Ableton Live **Preferences -> Link / Tempo / MIDI -> MIDI Ports**, locate **`Output: Ableton_Clock_Out`** and turn **Sync = On**.

### 3. Python Environment
Requires **Python 3.10+**. Install the required packages:

```bash
pip install numpy torch python-osc mido python-rtmidi

Quick Start


Step 1: Extract Automation from .als

bash
python extract_cc_osc.py
Use code with caution.
1. Configure the maximum slot limit, minimum knob movement threshold (%), minimum breakpoints, and Loop-only capture in the startup dialog.
2. Select one or more .als project files.
3. Review the detected parameter count in osc_map.json and confirm Stage 2 to export scenes_osc.json.

Step 2: Train the VAE Model

bash
python train_osc.py
Use code with caution.
Reads scenes_osc.json, trains FastKnobVAE for 150 epochs, and saves the model weights to multi_cc_vae.pth.

Step 3: Perform Live via OSC

bash
python play_osc_gui.py
Use code with caution.
1. Open your target project in Ableton Live before launching play_osc_gui.py so auto-calibration can map live parameter ranges.
2. Press Play in Ableton Live.
3. Use the GUI controls to adjust pattern change intervals (1–64 bars), toggle Stepped Mode, enable/disable specific tracks, or trigger mutations (Space / 1) and rollbacks (Z / 2).


├── extract_cc_osc.py   # .als XML parser, loop slicer, and dataset builder
├── train_osc.py        # FastKnobVAE training script
├── play_osc_gui.py     # Real-time OSC performer, auto-calibrator, and Tkinter GUI
├── osc_map.json        # Generated parameter metadata & OSC addresses (after Step 1)
├── scenes_osc.json     # Normalized [N x Channels x 96] training tensor (after Step 1)
└── multi_cc_vae.pth    # Trained PyTorch model weights (after Step 2)

