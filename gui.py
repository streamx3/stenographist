#!/usr/bin/env python3
"""Stenographist GUI: tray icon + floating overlay + global hotkeys for live Whisper dictation.

GTK 3 (PyGObject) on X11 / Cinnamon.
  Alt+F6   tap  = dictation on/off          hold = push-to-talk (talk while held, typed on release)
  Alt+F12  stop everything: abort decoding, drop buffered speech, mute the mic, type nothing
Tray icon (left click = on/off, right click = menu) for language, model, device and overlay mode.
Settings persist in ~/.config/stenographist/config.json.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import queue
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("XApp", "1.0")
import cairo  # noqa: E402
from gi.repository import Gdk, GLib, Gtk, Pango, XApp  # noqa: E402

import numpy as np  # noqa: E402

from dictate import (CACHE_DIR, MODELS_DIR, SR, ModelMissing, Segmenter, Transcriber, XTestTyper,  # noqa: E402
                     log, pick_device, resolve_model)
from downloader import CATALOG  # noqa: E402

# Run in a helper process: compiling a model holds Python's GIL (would freeze the UI) and fills CACHE_DIR,
# so the in-process load right after is quick.
PRECOMPILE = "import sys, openvino_genai as g; g.WhisperPipeline(sys.argv[1], sys.argv[2], CACHE_DIR=sys.argv[3])"

from paths import CLIPS, CONFIG, LOCK, ROOT, have_model, legacy_running, migrate  # noqa: E402
DEFAULTS = {
    "model": "small-int8",
    "device": "CPU",
    "languages": ["en", "uk"],  # allowed languages: one = forced, several = auto-detect among only these
    "block_russian": True,      # decoder can't emit ыэъё or common Russian-only words, even inside Ukrainian
    "save_clips": False,        # keep each phrase as WAV + what was typed (local only), for tuning
    "overlay": "auto",          # auto | always | never
    "overlay_pos": None,        # [x, y] once dragged
    "silence": 0.7,
    "hotkey_dictate": "<Alt>F6",
    "hotkey_cancel": "<Alt>F12",
    "hold_ms": 450,
    "prompt": "",
}
MODELS = [name for name, _ in CATALOG]  # downloaded only when picked in the downloader, never on their own
LANGS = [("en", "English"), ("uk", "Українська"), ("pl", "Polski"), ("de", "Deutsch"),
         ("fr", "Français"), ("es", "Español"), ("it", "Italiano"), ("cs", "Čeština")]  # Russian deliberately absent
STATE_UI = {  # state -> (tray icon, dot colour, label)
    "loading": ("content-loading-symbolic", "#f5c211", "Loading…"),
    "paused": ("microphone-sensitivity-muted-symbolic", "#9a9996", "Paused"),
    "listening": ("microphone-sensitivity-high-symbolic", "#ed333b", "Listening"),
    "transcribing": ("emblem-synchronizing-symbolic", "#ffa348", "Transcribing…"),
    "error": ("dialog-error-symbolic", "#ed333b", "Error"),
}


def load_config() -> dict:
    cfg, saved = dict(DEFAULTS), {}
    try:
        saved = json.loads(CONFIG.read_text())
    except FileNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001
        log(f"! bad config {CONFIG}: {e}")
    cfg.update(saved)
    old = cfg.pop("language", None)  # older single-language setting
    if old and "languages" not in saved:
        cfg["languages"] = [old]
    cfg["languages"] = [code for code in cfg["languages"] if code != "ru"] or ["en", "uk"]  # never Russian
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))


def save_clip(audio: np.ndarray, text: str, lang: str, model: str, secs: float) -> None:
    """Keep one phrase for offline tuning: clips/<time>.wav + a line in clips/index.tsv."""
    import wave

    CLIPS.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.wav"
    with wave.open(str(CLIPS / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    with open(CLIPS / "index.tsv", "a", encoding="utf-8") as f:
        f.write(f"{name}\t{lang}\t{model}\t{secs:.2f}\t{text}\n")


def ui(fn, *args) -> None:
    """Run fn(*args) on the GTK main thread."""
    GLib.idle_add(lambda: (fn(*args), False)[1])


# --------------------------------------------------------------------------- engine (worker thread)

def open_mic(sd, q: queue.Queue):
    """Mic stream feeding 16 kHz mono float32 chunks into q. Falls back to the device's native rate (+ resampling)
    for mics/hosts that refuse 16 kHz."""
    try:
        return sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=SR // 10,
                              callback=lambda d, f, t, s: q.put(d[:, 0].copy()))
    except sd.PortAudioError as e:
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        log(f"mic refused {SR} Hz ({e}); recording at {rate} Hz and resampling")

        def cb(d, f, t, s):
            x = d[:, 0]
            n = max(1, int(round(len(x) * SR / rate)))
            q.put(np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32))

        return sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=rate // 10, callback=cb)


class FakeMic:
    """Stands in for sounddevice.InputStream in tests: plays a file into the queue in real time."""

    def __init__(self, path: str, q: queue.Queue):
        from dictate import load_audio

        self.audio, self.q, self.stopped = load_audio(path), q, threading.Event()

    def start(self):
        def pump():
            for i in range(0, len(self.audio), SR // 10):
                if self.stopped.wait(0.1):
                    return
                self.q.put(self.audio[i:i + SR // 10])
            while not self.stopped.wait(0.1):  # then silence
                self.q.put(np.zeros(SR // 10, dtype=np.float32))
        threading.Thread(target=pump, daemon=True).start()

    def stop(self):
        self.stopped.set()

    close = stop


class Engine(threading.Thread):
    """Owns the mic, VAD, Whisper and the typer. Controlled through a command queue."""

    def __init__(self, cfg: dict, app: "App"):
        super().__init__(daemon=True, name="engine")
        self.cfg, self.app = cfg, app
        self.cmds: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.asr: Transcriber | None = None

    # ---- thread-safe API
    def listen(self, on: bool) -> None:
        self.cmds.put(("listen", on))

    def stop_all(self) -> None:
        self.cancel.set()
        self.cmds.put(("cancel",))

    def reload(self) -> None:
        self.cancel.set()
        self.cmds.put(("reload",))

    def set_languages(self, langs) -> None:
        self.cmds.put(("lang", list(langs)))

    def quit(self) -> None:
        self.cancel.set()
        self.cmds.put(("quit",))

    # ---- internals
    def _state(self, s: str, detail: str = "") -> None:
        ui(self.app.on_state, s, detail)

    def _superseded(self) -> bool:
        """A newer model/device choice (or quit) is waiting: abandon the current load."""
        return any(cmd[0] in ("reload", "quit") for cmd in list(self.cmds.queue))

    def _load(self) -> None:
        """Build the model in a helper process (fills the OpenVINO cache; can take a minute on the GPU) while the
        UI stays responsive, then load the cached build in-process (the constructor holds the GIL, so it has to be
        quick). A newer choice kills the build in progress instead of queueing behind it."""
        self.asr = None
        c = self.cfg
        model, want = c["model"], c["device"]
        self._state("loading", f"{model} on {want}")
        try:
            model_dir = resolve_model(model)
            device = pick_device(want)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            with tempfile.TemporaryFile("w+") as errf:
                proc = subprocess.Popen([sys.executable, "-c", PRECOMPILE, str(model_dir), device, str(CACHE_DIR)],
                                        stdout=subprocess.DEVNULL, stderr=errf)
                while proc.poll() is None:
                    if self._superseded():
                        proc.kill()
                        proc.wait()
                        log(f"load of {model} on {device} abandoned for a newer choice")
                        return
                    slow = " — the first GPU build takes up to a minute" if device.startswith("GPU") else ""
                    self._state("loading", f"{model} on {device} · {time.time() - t0:.0f}s{slow}")
                    time.sleep(0.5)
                if proc.returncode != 0:
                    errf.seek(0)
                    lines = [ln for ln in errf.read().splitlines() if ln.strip() and "Warning" not in ln]
                    raise RuntimeError(lines[-1] if lines else f"model build exited with {proc.returncode}")
            log(f"{model} built for {device} in {time.time() - t0:.1f}s")
            self.asr = Transcriber(model, device, c["languages"], "transcribe", c["prompt"] or None, 1,
                                   block_russian=c["block_russian"])
            self._state("paused", f"{model} on {self.asr.device}")
        except ModelMissing:
            log(f"{model} isn't downloaded")
            self._state("error", f"{model} isn't downloaded · menu → Download models…")
        except Exception as e:  # noqa: BLE001
            log(f"! model load failed: {e}")
            self._state("error", f"{model} on {want}: {str(e).splitlines()[-1][:120]}")

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self._state("error", f"engine crashed: {str(e)[:100]} — quit and restart")

    def _run(self) -> None:
        import sounddevice as sd

        self.typer = XTestTyper()
        self._load()
        audio_q: queue.Queue = queue.Queue()
        stream = None
        seg = Segmenter(self.cfg["silence"], 20.0, 0.3, 0.5)
        pending: list[np.ndarray] = []
        last = {"text": "", "t": 0.0}

        def close_stream():
            nonlocal stream
            if stream is not None:
                stream.stop()
                stream.close()
                stream = None
                while not audio_q.empty():
                    audio_q.get_nowait()
                ui(self.app.on_level, 0.0)

        while True:
            # ---- commands
            block = stream is None and not pending
            try:
                cmd = self.cmds.get(timeout=0.3) if block else self.cmds.get_nowait()
            except queue.Empty:
                cmd = None
            while cmd is not None:
                kind = cmd[0]
                if kind == "listen" and cmd[1]:
                    if self.asr is not None and stream is None:
                        self.cancel.clear()
                        seg.reset()
                        try:
                            if os.environ.get("STENOGRAPHIST_FAKE_MIC"):  # tests: replay a file as the mic
                                stream = FakeMic(os.environ["STENOGRAPHIST_FAKE_MIC"], audio_q)
                            else:
                                stream = open_mic(sd, audio_q)
                            stream.start()
                            self._state("listening")
                        except Exception as e:  # noqa: BLE001
                            log(f"! microphone: {e}")
                            stream = None
                            ui(self.app.on_text, "", f"microphone error: {str(e)[:90]}", False)
                            self._state("paused")
                elif kind == "listen":
                    if stream is not None:
                        # drain what the mic already captured, then finish the phrase in progress
                        chunks = []
                        while not audio_q.empty():
                            chunks.append(audio_q.get_nowait())
                        close_stream()
                        for c in chunks:
                            pending.extend(seg.push(c))
                        if (u := seg.flush()) is not None:
                            pending.append(u)
                    if not pending and self.asr is not None:
                        self._state("paused")
                elif kind == "cancel":
                    close_stream()
                    seg.reset()
                    pending.clear()
                    self.cancel.clear()
                    ui(self.app.on_text, "", "stopped — nothing typed", False)
                    if self.asr is not None:
                        self._state("paused")
                elif kind == "reload":
                    close_stream()
                    seg.reset()
                    pending.clear()
                    self.cancel.clear()
                    self._load()
                elif kind == "lang":
                    if self.asr is not None:
                        self.asr.set_languages(cmd[1])
                elif kind == "quit":
                    close_stream()
                    return
                try:
                    cmd = self.cmds.get_nowait()
                except queue.Empty:
                    cmd = None

            # ---- audio -> utterances
            if stream is not None:
                try:
                    chunks = [audio_q.get(timeout=0.1)]
                except queue.Empty:
                    chunks = []
                while not audio_q.empty():
                    chunks.append(audio_q.get_nowait())
                if chunks:
                    audio = np.concatenate(chunks)
                    rms = float(np.sqrt(np.mean(audio[-SR // 10:] ** 2)) + 1e-9)
                    ui(self.app.on_level, min(1.0, max(0.0, (20 * math.log10(rms) + 60) / 50)))
                    pending.extend(seg.push(audio))

            # ---- utterances -> text -> keystrokes
            if pending and self.asr is not None:
                utt = pending.pop(0)
                self._state("transcribing")
                partial: list[str] = []

                def on_chunk(c: str) -> None:
                    partial.append(c)
                    ui(self.app.on_text, "".join(partial).strip(), "", True)

                ctx = last["text"] if time.time() - last["t"] < 30 else ""
                t0 = time.time()
                try:
                    text = self.asr(utt, ctx, on_chunk, self.cancel)
                except Exception as e:  # noqa: BLE001
                    log(f"! transcription failed: {e}")
                    text = ""
                dt = time.time() - t0
                if self.cfg.get("save_clips") and not self.cancel.is_set():
                    try:
                        save_clip(utt, text, self.asr.last_language, self.cfg["model"], dt)
                    except Exception as e:  # noqa: BLE001
                        log(f"! couldn't save clip: {e}")
                if self.cancel.is_set():
                    pass  # the queued "cancel"/"reload" command cleans up
                elif text:
                    log(f"✍  {text}   [{len(utt) / SR:.1f}s audio → {dt:.2f}s on {self.asr.device}]")
                    self.typer.type(text + " ")
                    last.update(text=text, t=time.time())
                    ui(self.app.on_text, text, f"{self.asr.last_language} · {len(utt) / SR:.1f}s → {dt:.1f}s", False)
                else:
                    ui(self.app.on_text, "", "(nothing recognised)", False)
                if not self.cancel.is_set():
                    self._state("listening" if stream is not None else ("transcribing" if pending else "paused"))


# --------------------------------------------------------------------------- global hotkeys (X11 key grabs)

class Hotkeys(threading.Thread):
    """Grabs keys on the X root window (so the focused app never sees them) and reports press/release.

    bindings: list of (accelerator like "<Alt>F6", on_press(), on_release(held_seconds)).
    """

    def __init__(self, bindings, on_error):
        super().__init__(daemon=True, name="hotkeys")
        self.on_error = on_error
        self.keys = []
        for accel, press, release in bindings:
            keyval, mods = Gtk.accelerator_parse(accel)
            if not keyval:
                on_error(f"can't parse hotkey {accel!r}")
                continue
            m = int(mods) & (1 | 4 | 8)  # Shift, Control, Mod1(Alt)
            if mods & (Gdk.ModifierType.SUPER_MASK | Gdk.ModifierType.MOD4_MASK):
                m |= 64  # Mod4
            self.keys.append((accel, keyval, m, press, release))

    def run(self) -> None:
        from Xlib import X, display, error

        d = display.Display()
        root = d.screen().root
        by_code = {}
        for accel, keyval, mods, press, release in self.keys:
            kc = d.keysym_to_keycode(keyval)
            ec = error.CatchError(error.BadAccess)
            for lock in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):  # CapsLock / NumLock variants
                root.grab_key(kc, mods | lock, True, X.GrabModeAsync, X.GrabModeAsync, onerror=ec)
            d.sync()
            if ec.get_error():
                ui(self.on_error, f"{accel} is already taken by another app")
                continue
            by_code[kc] = (press, release)
        down: dict[int, int] = {}  # keycode -> X time of press (ms)
        pending_release = None  # (keycode, x_time, deadline): a release may be half of an autorepeat pair

        def fire_release():
            nonlocal pending_release
            kc, x_time, _ = pending_release
            pending_release = None
            t0 = down.pop(kc, None)
            if t0 is not None:
                ui(by_code[kc][1], ((x_time - t0) & 0xFFFFFFFF) / 1000.0)

        while True:
            if not d.pending_events():
                select.select([d], [], [], 0.03 if pending_release else 1.0)
            if pending_release and not d.pending_events() and time.monotonic() >= pending_release[2]:
                fire_release()
            while d.pending_events():
                ev = d.next_event()
                kc = getattr(ev, "detail", None)
                if kc not in by_code:
                    continue
                if ev.type == X.KeyRelease:
                    if pending_release:
                        fire_release()
                    pending_release = (kc, ev.time, time.monotonic() + 0.04)
                elif ev.type == X.KeyPress:
                    if pending_release and pending_release[0] == kc:
                        if ev.time - pending_release[1] <= 2:
                            pending_release = None  # X autorepeat: fake release+press pair, ignore
                            continue
                        fire_release()  # a real release followed by a new press (events arrived late)
                    if kc in down:
                        continue
                    down[kc] = ev.time
                    ui(by_code[kc][0])


# --------------------------------------------------------------------------- floating overlay

CSS = b"""
.pill { background-color: rgba(28,28,30,0.90); border-radius: 20px; padding: 6px 8px 6px 14px;
        border: 1px solid rgba(255,255,255,0.08); }
.pill label { color: #f6f5f4; }
.pill .state { font-weight: bold; }
.pill .partial { color: #a8a8a8; font-style: italic; }
.pill .meta { color: #8a8a8a; font-size: 85%; }
.pill button { min-height: 22px; min-width: 22px; padding: 2px; color: #f6f5f4; border-radius: 12px; }
.pill button:hover { background-color: rgba(255,255,255,0.12); }
.pill levelbar trough { min-height: 6px; background-color: rgba(255,255,255,0.10); border: none; border-radius: 3px; }
.pill levelbar block.filled { background-color: #57e389; border-radius: 3px; }
.pill levelbar block.empty { background-color: transparent; }
"""


class Overlay(Gtk.Window):
    def __init__(self, app: "App"):
        super().__init__(type=Gtk.WindowType.POPUP)  # override-redirect: never steals focus
        self.app = app
        self.set_keep_above(True)
        self.set_app_paintable(True)
        screen = self.get_screen()
        if screen.get_rgba_visual() and screen.is_composited():
            self.set_visual(screen.get_rgba_visual())
        self.connect("draw", self._clear)
        prov = Gtk.CssProvider()
        prov.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(screen, prov, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        pill.get_style_context().add_class("pill")

        # left part: drag handle with status dot + state
        handle = Gtk.EventBox()
        hbox = Gtk.Box(spacing=8)
        self.dot = Gtk.Label()
        self.state = Gtk.Label(xalign=0)
        self.state.get_style_context().add_class("state")
        hbox.pack_start(self.dot, False, False, 0)
        hbox.pack_start(self.state, False, False, 0)
        handle.add(hbox)
        handle.connect("button-press-event", self._drag_start)
        handle.connect("motion-notify-event", self._drag_move)
        handle.connect("button-release-event", self._drag_end)
        handle.set_tooltip_text("drag to move")
        self._drag = None

        self.level = Gtk.LevelBar(min_value=0, max_value=1)
        self.level.set_size_request(70, -1)
        self.level.set_valign(Gtk.Align.CENTER)
        for n in ("low", "high", "full"):
            self.level.remove_offset_value(n)

        textbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.text = Gtk.Label(xalign=0)
        self.text.set_ellipsize(Pango.EllipsizeMode.START)
        self.text.set_max_width_chars(60)
        self.text.set_width_chars(28)
        self.meta = Gtk.Label(xalign=0)
        self.meta.get_style_context().add_class("meta")
        textbox.pack_start(self.text, False, False, 0)
        textbox.pack_start(self.meta, False, False, 0)
        textbox.set_valign(Gtk.Align.CENTER)

        def button(icon, tip, cb):
            b = Gtk.Button.new_from_icon_name(icon, Gtk.IconSize.BUTTON)
            b.set_relief(Gtk.ReliefStyle.NONE)
            b.set_tooltip_text(tip)
            b.set_can_focus(False)
            b.connect("clicked", lambda *_: cb())
            return b

        self.btn_mic = button("microphone-sensitivity-high-symbolic", "dictation on/off (Alt+F6)", app.toggle)
        self.btn_stop = button("user-trash-symbolic", "stop & discard: type nothing (Alt+F12)", app.stop_all)
        self.btn_menu = button("view-more-symbolic", "settings", lambda: app.menu.popup_at_widget(
            self.btn_menu, Gdk.Gravity.NORTH, Gdk.Gravity.SOUTH, None))

        pill.pack_start(handle, False, False, 0)
        pill.pack_start(self.level, False, False, 0)
        pill.pack_start(textbox, True, True, 0)
        for b in (self.btn_mic, self.btn_stop, self.btn_menu):
            pill.pack_start(b, False, False, 0)
        self.add(pill)
        self._pos_lost = False
        self._layout = None
        self._replace_timers = []
        self.connect("size-allocate", lambda *_: self._place())
        screen.connect("monitors-changed", self._monitors_changed)
        screen.connect("size-changed", self._monitors_changed)
        self._hide_timer = 0

    def _clear(self, _w, cr) -> bool:
        cr.set_source_rgba(0, 0, 0, 0)
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        return False

    @staticmethod
    def _on_some_monitor(x: int, y: int, w: int, h: int) -> tuple[int, int] | None:
        """(x, y) pulled fully inside the monitor that holds the window's centre, or None when that
        centre is on no connected monitor (e.g. the saved spot was on a screen that is now unplugged).
        X11 merges all monitors into one virtual screen, so a stale position can point at empty space."""
        disp = Gdk.Display.get_default()
        cx, cy = x + w // 2, y + h // 2
        for i in range(disp.get_n_monitors()):
            mon = disp.get_monitor(i)
            g = mon.get_geometry()
            if g.x <= cx < g.x + g.width and g.y <= cy < g.y + g.height:
                wa = mon.get_workarea()
                return (max(wa.x, min(x, wa.x + wa.width - w)),
                        max(wa.y, min(y, wa.y + wa.height - h)))
        return None

    def _place(self) -> None:
        if self._drag:
            return
        w, h = self.get_size()
        pos = self.app.cfg.get("overlay_pos")
        spot = self._on_some_monitor(int(pos[0]), int(pos[1]), w, h) if pos else None
        if pos and not spot and not self._pos_lost:
            log(f"saved overlay position {pos[0]},{pos[1]} is off every monitor; using the primary monitor")
        self._pos_lost = bool(pos and not spot)
        if not spot:  # default: bottom-centre of the primary monitor's work area (above the panel)
            disp = Gdk.Display.get_default()
            mon = disp.get_primary_monitor() or disp.get_monitor(0)
            wa = mon.get_workarea()
            spot = (wa.x + (wa.width - w) // 2, wa.y + wa.height - h - 28)
        self.move(*spot)

    def _monitors_changed(self, *_) -> None:
        """Called (often several times in a burst) when screens are plugged, unplugged or rearranged."""
        disp = Gdk.Display.get_default()
        mons = []
        for i in range(disp.get_n_monitors()):
            g = disp.get_monitor(i).get_geometry()
            mons.append(f"{g.width}x{g.height}+{g.x}+{g.y}")
        layout = ", ".join(mons)
        if layout != self._layout:
            self._layout = layout
            log("monitor layout: " + layout)
        for t in self._replace_timers:
            if t:
                GLib.source_remove(t)

        def replace(i):
            self._place()
            self._replace_timers[i] = 0
            return False
        # place once the burst settles, and again later: the panel/work area updates after the screens
        self._replace_timers = [GLib.timeout_add(ms, replace, i) for i, ms in enumerate((300, 1500))]

    def reset_position(self) -> None:
        self.app.cfg["overlay_pos"] = None
        save_config(self.app.cfg)
        self._place()
        self.show_for(None if self.app.cfg["overlay"] == "always" else 4)

    def _drag_start(self, _w, ev) -> None:
        x, y = self.get_position()
        self._drag = (ev.x_root - x, ev.y_root - y)

    def _drag_move(self, _w, ev) -> None:
        if self._drag:
            self.move(int(ev.x_root - self._drag[0]), int(ev.y_root - self._drag[1]))

    def _drag_end(self, *_):
        if self._drag:
            self._drag = None
            self.app.cfg["overlay_pos"] = list(self.get_position())
            save_config(self.app.cfg)

    def set_state(self, state: str, detail: str) -> None:
        icon, colour, label = STATE_UI[state]
        self.dot.set_markup(f'<span foreground="{colour}" size="large">●</span>')
        self.state.set_text(label)
        if state in ("loading", "error"):
            self.set_text(detail, "", False)
        self.btn_mic.get_image().set_from_icon_name(
            "microphone-sensitivity-muted-symbolic" if state == "listening" else "microphone-sensitivity-high-symbolic",
            Gtk.IconSize.BUTTON)
        self.btn_mic.set_tooltip_text("mute (Alt+F6)" if state == "listening" else "start dictation (Alt+F6)")
        self.btn_mic.set_sensitive(state not in ("loading", "error"))
        if state != "listening":
            self.level.set_value(0)

    def set_text(self, text: str, meta: str, partial: bool) -> None:
        self.text.set_text(text)
        ctx = self.text.get_style_context()
        (ctx.add_class if partial else ctx.remove_class)("partial")
        self.meta.set_text(meta)
        self.meta.set_visible(bool(meta))

    def show_for(self, seconds: float | None) -> None:
        """Show now; hide after `seconds` (None = stay)."""
        if self._hide_timer:
            GLib.source_remove(self._hide_timer)
            self._hide_timer = 0
        self._place()
        self.show_all()
        self.meta.set_visible(bool(self.meta.get_text()))
        if seconds is not None:
            def hide():
                self._hide_timer = 0
                self.hide()
                return False
            self._hide_timer = GLib.timeout_add(int(seconds * 1000), hide)


# --------------------------------------------------------------------------- app: tray + menu + glue

class App:
    def __init__(self):
        self.cfg = load_config()
        self.state = "loading"
        self.listening = False
        self.press = None  # (was_listening, monotonic time) while the dictation key is down
        self.want_listen = False

        import openvino as ov

        self.devices = [d for d in ov.Core().available_devices if d.split(".")[0] in ("CPU", "GPU", "NPU")]
        if self.cfg["device"] not in self.devices and self.cfg["device"] != "AUTO":
            self.cfg["device"] = "CPU"

        self.menu = self._build_menu()
        self.overlay = Overlay(self)
        self.tray = XApp.StatusIcon()
        self.tray.set_name("stenographist")
        self.tray.set_secondary_menu(self.menu)
        try:
            self.tray.connect("activate", lambda *_: self.toggle())
        except TypeError:
            self.tray.set_primary_menu(self.menu)

        self.engine = Engine(self.cfg, self)
        self.engine.start()
        Hotkeys([
            (self.cfg["hotkey_dictate"], self.on_dictate_press, self.on_dictate_release),
            (self.cfg["hotkey_cancel"], self.stop_all, lambda _held: None),
        ], self.on_hotkey_error).start()
        self.on_state("loading", f"{self.cfg['model']} on {self.cfg['device']}")
        self.downloader = None
        if not any(MODELS_DIR.glob("whisper-*-ov/openvino_encoder_model.xml")):
            GLib.timeout_add(600, lambda: (self.open_downloader(), False)[1])  # first start: nothing to run yet

    # ---- menu
    def _build_menu(self) -> Gtk.Menu:
        menu = Gtk.Menu()
        hk, hc = self.cfg["hotkey_dictate"], self.cfg["hotkey_cancel"]
        pretty = lambda a: Gtk.accelerator_get_label(*Gtk.accelerator_parse(a))  # noqa: E731
        self.mi_toggle = Gtk.CheckMenuItem(label=f"Dictation   ({pretty(hk)}: tap on/off, hold to talk)")
        self.mi_toggle_handler = self.mi_toggle.connect("toggled", lambda w: self.set_listening(w.get_active()))
        menu.append(self.mi_toggle)
        mi = Gtk.MenuItem(label=f"Stop & discard   ({pretty(hc)})")
        mi.connect("activate", lambda *_: self.stop_all())
        menu.append(mi)
        menu.append(Gtk.SeparatorMenuItem())

        def radio_submenu(title, options, current, on_pick):
            item = Gtk.MenuItem(label=title)
            sub = Gtk.Menu()
            group = None
            for value, label in options:
                r = Gtk.RadioMenuItem.new_with_label_from_widget(group, label)
                group = group or r
                r.set_active(value == current)
                r.connect("toggled", lambda w, v=value: w.get_active() and on_pick(v))
                sub.append(r)
            item.set_submenu(sub)
            menu.append(item)

        item = Gtk.MenuItem(label="Languages")
        sub = Gtk.Menu()
        self.lang_items = {}
        for code, label in LANGS:
            ci = Gtk.CheckMenuItem(label=label)
            ci.set_active(code in self.cfg["languages"])
            ci.connect("toggled", lambda w, c=code: self.pick_language(c, w))
            sub.append(ci)
            self.lang_items[code] = ci
        sub.append(Gtk.SeparatorMenuItem())
        hint = Gtk.MenuItem(label="one ticked = forced · several = detect among them")
        hint.set_sensitive(False)
        sub.append(hint)
        item.set_submenu(sub)
        menu.append(item)

        radio_submenu("Model", [(m, m if have_model(m) else f"{m}   (not downloaded)") for m in MODELS],
                      self.cfg["model"], self.pick_model)
        mi = Gtk.MenuItem(label="Download models…")
        mi.set_tooltip_text("pick speech models to download; shows their size and checks free disk space")
        mi.connect("activate", lambda *_: self.open_downloader())
        menu.append(mi)
        radio_submenu("Device", [(d, d) for d in self.devices], self.cfg["device"], self.pick_device)
        radio_submenu("Overlay", [("auto", "Show while dictating"), ("always", "Always show"), ("never", "Hidden")],
                      self.cfg["overlay"], self.pick_overlay)
        mi = Gtk.MenuItem(label="Reset overlay position")
        mi.set_tooltip_text("move the overlay back to the bottom centre of the primary monitor")
        mi.connect("activate", lambda *_: self.overlay.reset_position())
        menu.append(mi)
        mi = self.save_item = Gtk.CheckMenuItem(label="Save recordings for tuning")
        mi.set_active(bool(self.cfg.get("save_clips")))
        mi.set_tooltip_text(f"each phrase is kept as a WAV + what was typed, in {CLIPS} (local only)")
        mi.connect("toggled", lambda w: self.pick_save_clips(w.get_active()))
        menu.append(mi)
        menu.append(Gtk.SeparatorMenuItem())
        mi = Gtk.MenuItem(label="Quit")
        mi.connect("activate", lambda *_: self.quit())
        menu.append(mi)
        menu.show_all()
        return menu

    def pick_language(self, code, item):
        langs = [c for c, _ in LANGS if self.lang_items[c].get_active()]
        if not langs:  # keep at least one
            item.set_active(True)
            return
        self.cfg["languages"] = langs
        save_config(self.cfg)
        self.engine.set_languages(langs)
        log(f"languages: {', '.join(langs)}")

    def pick_model(self, model):
        if not have_model(model):  # never download on a click: open the downloader with it ticked instead
            self.open_downloader(model)
            GLib.idle_add(self._rebuild_menu)  # put the radio back on the model in use
            return
        if model != self.cfg["model"]:
            self.cfg["model"] = model
            save_config(self.cfg)
            self.listening = False
            self.engine.reload()

    def _rebuild_menu(self):
        self.menu = self._build_menu()
        self.tray.set_secondary_menu(self.menu)
        if self.tray.get_primary_menu() is not None:
            self.tray.set_primary_menu(self.menu)
        return False

    def open_downloader(self, select: str | None = None):
        """The model download window, as its own process. When it closes: refresh the menu, and if the model in
        use was missing, switch to one that's now there."""
        if getattr(self, "downloader", None) is not None:
            return  # already open (it refuses a second copy anyway)
        cmd = [sys.executable, str(ROOT / "downloader.py")] + (["--select", select] if select else [])
        self.downloader = subprocess.Popen(cmd)
        self._had_models = {m for m in MODELS if have_model(m)}
        GLib.child_watch_add(GLib.PRIORITY_DEFAULT, self.downloader.pid, self._downloader_closed)

    def _downloader_closed(self, _pid, _status):
        self.downloader.wait()
        self.downloader = None
        self._rebuild_menu()
        now = [m for m in MODELS if have_model(m)]
        new = [m for m in now if m not in self._had_models]
        if new:
            log(f"downloaded: {', '.join(new)}")
        if not have_model(self.cfg["model"]) and (new or now):
            self.cfg["model"] = (new or now)[0]
            save_config(self.cfg)
            log(f"model: {self.cfg['model']}")
            self._rebuild_menu()
            self.engine.reload()
        elif self.state == "error" and have_model(self.cfg["model"]):  # it was missing and just got downloaded
            self.engine.reload()

    def pick_device(self, device):
        if device != self.cfg["device"]:
            self.cfg["device"] = device
            save_config(self.cfg)
            self.listening = False
            self.engine.reload()

    def pick_save_clips(self, on: bool):
        self.cfg["save_clips"] = on
        save_config(self.cfg)
        log(f"saving recordings to {CLIPS}" if on else "not saving recordings")

    def pick_overlay(self, mode):
        self.cfg["overlay"] = mode
        save_config(self.cfg)
        self._update_overlay_visibility()

    # ---- actions
    def set_listening(self, on: bool) -> None:
        if on and self.state == "loading":
            self.want_listen = True  # start as soon as the model is ready
            self.overlay.set_text("will start listening when the model is loaded", "", True)
            self._sync_toggle()
            return
        self.want_listen = False
        if on and self.state == "error":
            self._sync_toggle()
            return
        self.listening = on
        self.engine.listen(on)
        self._sync_toggle()

    def toggle(self) -> None:
        self.set_listening(not self.listening)

    def stop_all(self) -> None:
        self.listening = False
        self.engine.stop_all()
        self._sync_toggle()

    def on_dictate_press(self) -> None:
        log(f"hotkey down (listening={self.listening}, state={self.state})")
        self.press = (self.listening, time.monotonic())
        if not self.listening:
            self.set_listening(True)

        def mark_hold():
            if self.press and self.state == "listening":
                self.overlay.state.set_text("Listening (push-to-talk)")
            return False
        GLib.timeout_add(self.cfg["hold_ms"], mark_hold)

    def on_dictate_release(self, held: float) -> None:
        log(f"hotkey up after {held:.2f}s")
        was_on = self.press[0] if self.press else self.listening
        self.press = None
        if self.want_listen:  # pressed during loading: a tap arms it, a hold cancels
            self.want_listen = held * 1000 < self.cfg["hold_ms"]
            return
        if was_on or held * 1000 >= self.cfg["hold_ms"]:
            self.set_listening(False)  # tap while on = off; end of push-to-talk = off (+ type what was said)

    def on_hotkey_error(self, msg: str) -> None:
        log(f"! hotkey: {msg}")
        self.overlay.set_text(msg, "change it in " + str(CONFIG), False)
        self.overlay.show_for(8)

    def reload_config(self) -> None:
        """SIGHUP: re-read the config file (edited by hand, or by the tuning window). The model is reloaded only
        when a setting it depends on changed; e.g. switching "save recordings" doesn't interrupt dictation."""
        old = dict(self.cfg)
        self.cfg.update(load_config())
        log("config reloaded")
        if self.save_item.get_active() != bool(self.cfg.get("save_clips")):
            self.save_item.set_active(bool(self.cfg.get("save_clips")))  # its handler logs + saves the same value
        if self.cfg["overlay"] != old["overlay"]:
            self._update_overlay_visibility()
        if any(old.get(k) != self.cfg.get(k) for k in ("model", "device", "languages", "prompt", "block_russian",
                                                       "silence")):
            self.listening = False
            self.engine.reload()

    def quit(self) -> None:
        self.engine.quit()
        self.engine.join(timeout=3)
        Gtk.main_quit()

    # ---- engine callbacks (main thread)
    def on_state(self, state: str, detail: str = "") -> None:
        if state != self.state:
            log(f"state: {state} {detail}")
        if state == "listening" and self.state == "paused":
            self.overlay.set_text("", "", False)  # fresh session: drop the previous phrase
        self.state = state
        if state == "listening":
            self.listening = True
        elif state in ("paused", "error"):
            self.listening = False
        icon, _c, label = STATE_UI[state]
        self.tray.set_icon_name(icon)
        self.tray.set_tooltip_text(f"Stenographist — {label}" + (f"\n{detail}" if detail else ""))
        self.overlay.set_state(state, detail)
        self._sync_toggle()
        self._update_overlay_visibility()
        if state == "paused" and self.want_listen:
            self.set_listening(True)

    def on_level(self, v: float) -> None:
        self.overlay.level.set_value(v)

    def on_text(self, text: str, meta: str, partial: bool) -> None:
        self.overlay.set_text(text, meta, partial)

    def _sync_toggle(self) -> None:
        with self.mi_toggle.handler_block(self.mi_toggle_handler):
            self.mi_toggle.set_active(self.listening)

    def _update_overlay_visibility(self) -> None:
        mode = self.cfg["overlay"]
        if mode == "never":
            if self.state == "error":
                self.overlay.show_for(10)
            else:
                self.overlay.hide()
        elif mode == "always" or self.state in ("listening", "transcribing", "loading", "error"):
            self.overlay.show_for(None)
        else:  # auto & paused: linger so the last phrase stays readable
            self.overlay.show_for(4)


def old_app_running() -> bool:
    """The app's previous version (named whisper-live) is still running: say so instead of fighting it over the
    hotkeys and the mic. Its settings and clips move over once it has quit."""
    if not legacy_running():
        return False
    msg = "The old Whisper Live is still running.\nQuit it from its tray menu, then start Stenographist again."
    print(msg, file=sys.stderr)
    d = Gtk.MessageDialog(message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.OK, text="Stenographist")
    d.format_secondary_text(msg)
    d.set_position(Gtk.WindowPosition.CENTER)
    d.run()
    return True


def main() -> None:
    if old_app_running():
        return
    migrate(log)
    lock = open(LOCK, "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        pid = lock.read().strip()
        if pid.isdigit():
            os.kill(int(pid), signal.SIGUSR2)  # ask the running instance to show itself
        print("Stenographist is already running", file=sys.stderr)
        return
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()

    app = App()
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: (app.quit(), False)[1])
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, lambda: (app.quit(), False)[1])
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, lambda: (app.toggle(), True)[1])
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR2, lambda: (app.overlay.show_for(4), True)[1])
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGHUP, lambda: (app.reload_config(), True)[1])
    Gtk.main()


if __name__ == "__main__":
    main()
