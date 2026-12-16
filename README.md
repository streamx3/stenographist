# Stenographist

Live dictation for Linux (X11), Ukrainian and English. Press a hotkey and talk. Each time you pause, the phrase is
transcribed with Whisper (OpenAI's open speech model, run locally through Intel OpenVINO) and typed into whatever
has focus: a terminal, a browser field, an editor or a chat. Nothing leaves your machine.

```bash
stenographist           # GUI: tray icon + floating overlay (the main way to use it)
./run.sh [options]      # terminal mode, same engine (from a source checkout)
```

Formerly called *whisper-live*. The first start under the new name moves your settings and saved clips from the
old folders (`~/.config/whisper-live`, `~/.local/share/whisper-live`); quit the old version first.

## Install

Build the package and install it with apt, which pulls in the Ubuntu/Mint packages it needs (GTK bindings,
PortAudio, `python3-evdev`, …):

```bash
./build-deb.sh                                    # -> dist/stenographist_<version>_all.deb (~50 KB)
sudo apt install ./dist/stenographist_0.1.0_all.deb
```

The package holds only Stenographist's own files. Nothing that can be downloaded is bundled: the first start
opens a setup window with a progress bar that fetches, per user and without root,

- the Python libraries, the exact versions in `requirements.lock`, from PyPI (~600 MB) into
  `~/.local/share/stenographist/venv`;
- Intel's GPU driver (compute runtime) if the machine has an Intel GPU: Intel's own, unmodified release `.deb`s from
  GitHub (~110 MB), sha256-checked and unpacked into `~/.local/share/stenographist/gpu-runtime`. The system's
  driver isn't touched. If the download fails you can continue on the CPU.

If a system package is missing anyway, the window says which and offers to install it with apt, which asks
for your password (the desktop's own password dialog). Speech models are never downloaded on their own: see
below. `stenographist --setup` runs the setup again (repair, or retry the GPU driver).

`sudo apt remove stenographist` removes the program. Your own files stay; delete them by hand if you want:
`~/.config/stenographist` (settings), `~/.local/share/stenographist` (libraries, driver, models, clips),
`~/.cache/stenographist` (compiled-model cache).

## Hotkeys

| key | action |
|---|---|
| **Alt+F6** tap | dictation on / off |
| **Alt+F6** hold | push-to-talk: talk while holding; the phrase is typed when you let go |
| **Alt+F12** | stop & discard: aborts decoding, drops buffered speech, mutes the mic, types nothing |

The keys are grabbed on X11, so the focused app never sees them. They were chosen because Cinnamon leaves them free:
Alt+F1/F3/F4/F5/F7/F8/F9/F10 are window-manager shortcuts, and Alt+F2 and Ctrl+Alt+Space are grabbed by other apps.
You can change them in the config file. If you press the hotkey while a model is still loading, dictation starts
as soon as it's ready.

## GUI

- **Overlay pill** (bottom center, drag to move): status dot (red = listening, orange = transcribing, grey = paused),
  mic level, live text while Whisper decodes and the final text when it's typed, plus mic, discard and menu buttons.
  It never takes focus, so clicking it doesn't pull you out of the field you're typing in.
  The dragged spot is remembered, but only used while it's on a connected monitor. Unplug or rearrange screens and
  the pill moves back to the bottom centre of the primary monitor; plug the screen back and it returns to your spot.
- **Tray icon:** left click toggles dictation. Right click opens the menu:
  - Languages: checkboxes, English + Українська by default. Tick one to force it; tick several and detection
    chooses only among them. Russian is deliberately not offered.
  - Model: the downloaded ones; picking one marked *(not downloaded)* opens the downloader with it ticked
  - Download models…: the model downloader (below)
  - Device: CPU / GPU
  - Overlay: show while dictating, always, or hidden
  - Reset overlay position: back to the bottom centre of the primary monitor
- When dictation is off, the mic stream is closed, so the system's mic indicator goes off.
- Settings are saved in `~/.config/stenographist/config.json`. That file also holds the hotkeys, the pause length
  (`silence`), the hold threshold (`hold_ms`) and a vocabulary hint (`prompt`, e.g. `"OpenVINO, Kubernetes"`).
- **Switching model or device** builds the new model in a helper process. The UI stays responsive, and the
  overlay counts up ("Loading medium-int8 on GPU · 23s"). Pick something else meanwhile and the build in progress
  is dropped. Builds are cached (`~/.cache/stenographist/ov`), so the next load of the same model takes ~2 s.
- If the mic refuses 16 kHz, it records at the mic's native rate and resamples. A mic that can't be opened shows
  an error in the overlay; it doesn't kill the engine.
- `pkill -HUP -f gui.py` re-reads the config file, for settings that only live there (e.g. `prompt`).
- Running it a second time just shows the overlay of the running instance.
  `pkill -USR1 -f gui.py` toggles dictation from a script.
- Menu entry: installed by the package. To start on login, copy `/usr/share/applications/stenographist.desktop`
  to `~/.config/autostart/`.

## Speech models

Nothing is downloaded unless you pick it. The **model downloader** (tray menu → *Download models…*, or
`stenographist --models`) lists the models with their exact download size. You tick what you want, and it adds
up the total and checks it against free disk space (plus 1 GB spare for the compiled-model cache) before
*Download* is allowed. When no model is there yet, e.g. on first start, the app opens it for you, with nothing
ticked.

| model | size | |
|---|---|---|
| `tiny-int8` | 49 MB | fastest, many mistakes; Compare uses it to detect the language |
| `base-int8` | 85 MB | fast, rough; Compare uses it to detect the language |
| `small-int8` | 257 MB | recommended: about 1.5 s a phrase on the CPU |
| `small-fp16` | 493 MB | small for the GPU |
| `medium-int8` | 784 MB | better Ukrainian, about 6 s a phrase |
| `large-v3-turbo-int8` | 828 MB | accurate, about 8 s a phrase on the CPU |
| `large-v3-turbo-fp16` | 1.6 GB | most accurate, 7–11 s a phrase on the GPU |

They're OpenVINO's converted Whisper models from Hugging Face (`OpenVINO/whisper-*-ov`), pinned to the
repository's current commit. Every file is checked against the size and hash Hugging Face publishes (sha256 for
the weights). A download goes into `whisper-NAME-ov.part/` and becomes usable only when complete, so a stopped
download resumes where it left off. In a terminal: `stenographist --models --list` and
`stenographist --models --get small-int8`. Models live in `~/.local/share/stenographist/models` (or a checkout's
`models/`).

## How it works

- **Engine:** OpenVINO GenAI `WhisperPipeline` (`dictate.py`), with models from `OpenVINO/whisper-*-ov` on Hugging Face.
- **Languages:** Whisper picks the language by taking the most likely of its language tokens (`lang_to_id`).
  The app shrinks that list to your allowed languages, so a language left out (e.g. Russian, which Whisper
  often confuses with Ukrainian) can never be chosen, at no extra cost. The overlay shows the detected language.
- **No Russian inside phrases either:** even with Ukrainian detected, Whisper's shared vocabulary can slip
  Russian word forms in. 354 decoder tokens are banned outright: every token containing ы/э/ъ/ё (letters Ukrainian
  never uses), plus common Russian-only words made of shared letters (что, как, сейчас, хорошо, очень, только, …).
  Valid Ukrainian words (тебе, говорю, них, от, уже, …) are not on the list. In the worst case the model produces
  a loop, which the repetition guard drops, so it types nothing rather than Russian. To turn this off, set
  `"block_russian": false` in the config, or pass `--allow-russian` in terminal mode. The list is `RU_ONLY_WORDS`
  in `dictate.py`.
- **Phrase splitting:** Silero VAD (bundled with faster-whisper) ends a phrase after a 0.7 s pause. The previous
  phrase is passed as a prompt, so casing and punctuation carry across pauses.
- **Safety nets:** the decoder's token budget scales with the clip length. Repetition loops are detected by
  compression ratio, and stock noise hallucinations ("Thank you.", "Дякую за перегляд!") are dropped, so garbage
  never gets typed.
- **Typing:** X11 XTest. Each character goes on a spare keycode that has the same symbol in every layout group, so
  it's correct with us *or* ua active and handles any Unicode. It waits until you release Alt/Ctrl/Shift and never
  presses Enter.

## Tuning: which model hears you best

Open **Stenographist Tuning** from the menu (`stenographist-tuning`). It walks through three tabs; the tab titles
show the progress, and everything is buttons, no command line:

1. **Record:** switch on *Save recordings* (it tells the running app; the model stays loaded). Dictate ~20 phrases
   the way you normally would, and read the sentences shown, one at a time with a pause after each. They tick off
   as they're recorded. Clips are kept in `~/.local/share/stenographist/clips/` (local only).
2. **Review:** each clip with what was typed, and an edit box pre-filled with the best guess (the matching script
   sentence, or the typed text). Fix it and press Enter (= *Save & next*), or *Drop clip* for noise and cut-offs.
   Play / Use typed text / Use script sentence / Skip / Undo are buttons. Pause dictation (Alt+F6) or use
   headphones while clips play, or the playback gets typed into the edit box; the tab warns while the app runs.
3. **Compare:** tick models (the downloaded ones; *Download models…* gets more), pick where each clip's
   language comes from (detected by base like real use, by tiny, or the true one), press *Run*. A progress bar shows the model and clip being processed and the time left;
   then a table of wrong words and letters (overall, Ukrainian, English) and seconds per clip, best marked ★.
   Runs on the CPU at low priority, so you can keep dictating. Results are kept for next time.

The same steps work from a terminal: `tools/review_clips.py` and `tools/compare_models.py` (`--help` for options).

## Speed on this laptop (Core Ultra 5 125U)

| model | device | per phrase | |
|---|---|---|---|
| `small-int8` | CPU | **1.3–1.8 s** | default |
| `small-int8` / `small-fp16` | GPU | 1.6–3.4 s | works; offloads the CPU but isn't faster |
| `large-v3-turbo-fp16` | GPU | 7–11 s | best accuracy, too slow for live use |
| `large-v3-turbo-int8` | GPU | garbage | int8 turbo is broken on this GPU driver |
| `medium-int8` | CPU | 5.6–6 s | better Ukrainian, slow for live use |
| `large-v3-turbo-int8` | CPU | ~8 s | |

The 125U's iGPU has only 4 Xe cores, so for Whisper the 12 CPU cores are as fast or faster. Most of the time per
phrase is a fixed cost, because Whisper always encodes a 30 s window. Smaller models (`base-int8`) respond faster
but make more mistakes.

## Run from a source checkout

`./stenographist` works straight from a clone: without a `.venv` it runs the same first-start setup as the
package (per-user folders above). For development, a venv inside the checkout takes precedence, and so do a
`models/`, `.ov_cache/` and `gpu-runtime/` folder there:

```bash
python3 -m venv --system-site-packages .venv   # system site-packages: GTK bindings (python3-gi, XApp)
.venv/bin/pip install -r requirements.lock     # exact tested versions (requirements.txt: the top-level list)
./setup-gpu.sh                                 # optional: Intel GPU driver into ./gpu-runtime, no root needed
./run.sh --list-devices                        # CPU (+ GPU)
sed "s|^Exec=|Exec=$PWD/|" stenographist.desktop > ~/.local/share/applications/stenographist.desktop
```

A menu entry in `~/.local/share/applications` wins over the package's, so remove it if you install the package.
To use the checkout's models from the package, move them: `mv models ~/.local/share/stenographist/`.

**Why a newer Intel driver:** Ubuntu 24.04's `intel-opencl-icd` (23.43) is too old for OpenVINO 2026: GPU kernel
builds fail with `CL_OUT_OF_HOST_MEMORY`. `firstrun.py` (and `setup-gpu.sh`, which calls it) downloads Intel's
current release `.deb`s from GitHub (compute-runtime 26.44 + IGC 2.43), checks their sha256 and unpacks them;
`_env.sh` points the OpenCL loader there. Nothing is installed system-wide.

## Terminal mode (`./run.sh`)

`./run.sh --start-on -l en` (`-l` takes allowed languages, default `en,uk`; `-l auto` = any), `--file clip.wav` (test: print instead of type), `-m base-int8`, `-d GPU`, `--silence 0.5`,
`--list-inputs`. See `./run.sh --help`. In terminal mode the hotkey (Alt+F6 toggle) is only observed, not grabbed,
so the focused app sees it too.

## Notes

- X11 only. On Wayland, typing would need `ydotool` and the hotkeys a portal.
- The first GPU load compiles kernels (20–40 s). They're cached (`~/.cache/stenographist/ov`).
- OpenVINO's model constructor holds Python's GIL, which is why the first (slow) build runs in a helper process.
  Only the quick cached load happens in-process.
