#!/usr/bin/env python3
"""Stenographist: speak, pause, and your words are typed into the focused window.

  engine  : OpenVINO GenAI WhisperPipeline  (Intel iGPU / NPU / CPU)
  VAD     : Silero (bundled with faster-whisper) to cut speech into utterances
  output  : synthetic keystrokes into whatever has focus (X11 XTest, layout-proof, any Unicode)
  control : global hotkey (default Ctrl+Alt+Space) or `kill -USR1 <pid>` toggles dictation
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

SR = 16000
from paths import CACHE_DIR, MODELS_DIR  # noqa: E402  (per-user folders; a source checkout's own win)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def notify(msg: str) -> None:
    if shutil.which("notify-send"):
        subprocess.Popen(
            ["notify-send", "-a", "stenographist", "-t", "1500", "-h", "string:x-canonical-private-synchronous:stenographist", "Dictation", msg],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


# --------------------------------------------------------------------------- model / engine

class ModelMissing(RuntimeError):
    """The model isn't downloaded. Models are only ever downloaded when you pick them in the downloader."""


def resolve_model(name: str) -> Path:
    """'small-int8' -> <models>/whisper-small-int8-ov. Never downloads anything: see downloader.py."""
    p = Path(name).expanduser()
    if p.is_dir():
        return p
    short = name.removeprefix("OpenVINO/").removeprefix("whisper-").removesuffix("-ov")
    local = MODELS_DIR / f"whisper-{short}-ov"
    if not (local / "openvino_encoder_model.xml").exists():
        raise ModelMissing(f"{short} isn't downloaded. Download it: stenographist --models  "
                           f"(or: stenographist --models --get {short})")
    return local


def pick_device(want: str) -> str:
    import openvino as ov
    avail = ov.Core().available_devices
    if want.upper() == "AUTO":
        for d in ("GPU", "NPU", "CPU"):
            if any(a.startswith(d) for a in avail):
                return d
    if any(a.startswith(want.upper().split(".")[0]) for a in avail):
        return want.upper()
    log(f"! device {want} not available (have {avail}); falling back to CPU")
    if want.upper().startswith("GPU"):
        log("  for the Intel iGPU run ./setup-gpu.sh (no root) or: sudo apt install intel-opencl-icd")
    return "CPU"


# Whisper likes to "hear" these in noise; drop them when they are the whole utterance.
HALLUCINATIONS = {
    "you", "thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching",
    "bye", "subtitles by the amaraorg community", "so", "okay",
    "дякую", "дякую за перегляд", "спасибо", "спасибо за просмотр", "продолжение следует",
    "субтитры сделал dimatorzok", "редактор субтитров асинкевич корректор амельченко",
}


def _norm(t: str) -> str:
    return re.sub(r"[^\w\s]", "", t.lower()).strip()


# Letters Ukrainian never uses: any vocabulary token containing one is banned from decoding.
RU_ONLY_LETTERS = set("ыэъёЫЭЪЁ")
# Common Russian-only words built from letters both languages share (Ukrainian equivalent in comments of the
# review). Words that are also valid Ukrainian (тебе, говорю, них, от, он, уже, же, так, там, все, хочу, знаю,
# кого, сказала, уж, ...) are deliberately NOT listed. Banned only as whole-word tokens (" что", " Что"), so
# Ukrainian words that merely contain these letter sequences are unaffected.
RU_ONLY_WORDS = """
что чтобы чтоб как какой какая какое какие такой такая такое такие когда тогда всегда никогда где здесь
сейчас теперь хорошо плохо очень только тоже также потому почему зачем сегодня вчера надо нужно можно
нельзя конечно спасибо пожалуйста привет здравствуйте она оно они его ему него нее их мне меня тебя себя
был была было были будет будут есть нет да или если еще тот вот может можешь могу хочешь понимаю говорит
говорят сказал делать сделать чем почти много немного больше меньше лучше сколько ладно понятно ничего никто
вообще кто чего под между после около из с к и сразу опять снова всего человек время год работа работать
дело вопрос ответ
""".split()


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def russian_token_ids(model_dir: Path) -> list[int]:
    """Token ids that would spell Russian: any token with ы/э/ъ/ё, plus whole-word Russian-only tokens."""
    import json

    if (model_dir / "vocab.json").exists():
        vocab = json.loads((model_dir / "vocab.json").read_text())
    else:  # models converted with optimum-cli only ship tokenizer.json
        vocab = json.loads((model_dir / "tokenizer.json").read_text())["model"]["vocab"]
    dec = _gpt2_byte_decoder()
    words = set()
    for w in RU_ONLY_WORDS:
        words |= {" " + w, " " + w.capitalize(), " " + w.upper()}
    ids = []
    for tok, i in vocab.items():
        text = bytes(dec[ch] for ch in tok).decode("utf-8", "replace")
        if RU_ONLY_LETTERS & set(text) or text in words:
            ids.append(i)
    return sorted(ids)


class Transcriber:
    def __init__(self, model: str, device: str, languages, task: str, prompt: str | None, beams: int,
                 block_russian: bool = True):
        import openvino_genai as ov_genai

        self.model_dir = resolve_model(model)
        self.device = pick_device(device)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        log(f"loading {self.model_dir.name} on {self.device} (first GPU load compiles kernels, can take a while)...")
        self.pipe = ov_genai.WhisperPipeline(str(self.model_dir), self.device, CACHE_DIR=str(CACHE_DIR))
        cfg = self.pipe.get_generation_config()
        cfg.task = task
        cfg.return_timestamps = False
        cfg.max_new_tokens = 224
        cfg.num_beams = beams
        self.prompt = prompt or ""
        self.cfg = cfg
        self.all_langs = dict(cfg.lang_to_id)  # "<|en|>" -> token id, all 99 Whisper languages
        if block_russian:  # even inside Ukrainian phrases, the decoder can't spell Russian-only letters/words
            ru = russian_token_ids(self.model_dir)
            cfg.suppress_tokens = sorted(set(cfg.suppress_tokens) | set(ru))
            log(f"blocking {len(ru)} Russian-only tokens")
        self.last_language = ""
        self.set_languages(languages)
        self.pipe.generate(np.zeros(SR, dtype=np.float32), self.cfg)  # warm-up
        log(f"model ready in {time.time() - t0:.1f}s")

    def set_languages(self, languages) -> None:
        """Allowed languages: list or "en,uk". One = forced; several = auto-detect among them only
        (Whisper's language detection is an argmax over lang_to_id, so a language left out can never win);
        None / "auto" = any of the 99."""
        if isinstance(languages, str):
            languages = [] if languages.strip().lower() in ("", "auto") else languages.split(",")
        codes = [c.strip().lower() for c in (languages or []) if f"<|{c.strip().lower()}|>" in self.all_langs]
        if len(codes) == 1:
            self.cfg.lang_to_id = self.all_langs
            self.cfg.language = f"<|{codes[0]}|>"
        else:
            self.cfg.language = None
            self.cfg.lang_to_id = {f"<|{c}|>": self.all_langs[f"<|{c}|>"] for c in codes} if codes else self.all_langs
        self.languages = codes

    def __call__(self, audio: np.ndarray, context: str = "", on_text=None, cancel: threading.Event | None = None) -> str:
        """Transcribe one utterance. on_text(chunk) gets decoded pieces live; setting `cancel` aborts."""
        import openvino_genai as ov_genai

        # previous phrase as prompt keeps casing/punctuation flowing across pauses
        prompt = f"{self.prompt} {context}".strip()[-200:]
        self.cfg.initial_prompt = prompt or None
        # nobody says more than ~15 tokens/s: bound the decoder so a runaway loop can't stall for seconds
        self.cfg.max_new_tokens = min(224, int(len(audio) / SR * 15) + 20)
        streamer = None
        if on_text or cancel:
            def streamer(chunk: str):
                if cancel is not None and cancel.is_set():
                    return ov_genai.StreamingStatus.CANCEL
                if on_text:
                    on_text(chunk)
                return ov_genai.StreamingStatus.RUNNING
        res = self.pipe.generate(audio.astype(np.float32), self.cfg, streamer)
        text = res.texts[0]
        self.last_language = (getattr(res, "language", "") or "").strip("<|>")
        if cancel is not None and cancel.is_set():
            return ""
        text = re.sub(r"\s+", " ", text).strip()
        if _norm(text) in HALLUCINATIONS and len(audio) < 2.5 * SR:
            return ""
        # repetition loops ("ad ad ad ...") compress extremely well; Whisper itself uses 2.4 as the cut-off
        raw = text.encode()
        if len(raw) > 40 and len(raw) / len(zlib.compress(raw)) > 2.4:
            log(f"   (dropped repetitive output: {text[:60]!r}...)")
            return ""
        return text


# --------------------------------------------------------------------------- VAD segmentation

class Segmenter:
    """Accumulates audio; returns finished utterances when the speaker pauses."""

    def __init__(self, end_silence: float, max_utt: float, min_speech: float, threshold: float):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._vad = get_speech_timestamps
        self.pad = int(0.15 * SR)
        self.opts = VadOptions(threshold=threshold, min_speech_duration_ms=120,
                               min_silence_duration_ms=150, speech_pad_ms=150)
        self.end_silence = int(end_silence * SR)
        self.max_utt = int(max_utt * SR)
        self.min_speech = int(min_speech * SR)
        self.pre_roll = int(0.3 * SR)
        self.buf = np.zeros(0, dtype=np.float32)
        self._since_check = 0

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self._since_check = 0

    def _cut(self, ts: list[dict], upto: int) -> np.ndarray | None:
        speech = sum(min(s["end"], upto) - s["start"] for s in ts if s["start"] < upto)
        start = max(0, ts[0]["start"] - self.pre_roll)
        utt = self.buf[start:upto]
        self.buf = self.buf[upto:]
        return utt if speech >= self.min_speech else None

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        self.buf = np.concatenate([self.buf, chunk])
        self._since_check += len(chunk)
        if self._since_check < int(0.2 * SR):
            return []
        self._since_check = 0

        out: list[np.ndarray] = []
        ts = self._vad(self.buf, self.opts)
        if not ts:  # only silence: keep a little pre-roll
            self.buf = self.buf[-self.pre_roll:]
            return out
        tail_silence = len(self.buf) - (ts[-1]["end"] - self.pad)
        if tail_silence >= self.end_silence:
            if (u := self._cut(ts, ts[-1]["end"])) is not None:
                out.append(u)
        elif len(self.buf) >= self.max_utt:
            # too long without a real pause: cut at the last short gap, or hard-cut
            cut = (ts[-2]["end"] + ts[-1]["start"]) // 2 if len(ts) > 1 else len(self.buf)
            if (u := self._cut(ts, cut)) is not None:
                out.append(u)
        return out

    def flush(self) -> np.ndarray | None:
        if len(self.buf) < self.min_speech:
            self.reset()
            return None
        ts = self._vad(self.buf, self.opts)
        u = self._cut(ts, ts[-1]["end"]) if ts else None
        self.reset()
        return u


# --------------------------------------------------------------------------- keyboard: hotkey + typing

class XTestTyper:
    """Layout-proof X11 typing.

    Every character is put on a spare (unused) keycode with the same keysym in all groups/levels, then
    pressed via XTest. So the output is right whatever layout (us/ua/...) is active and for any Unicode
    character. Mappings are restored afterwards.
    """

    def __init__(self):
        from Xlib import X, XK, display
        from Xlib.ext import xtest

        self.X, self.XK, self.xtest = X, XK, xtest
        self.d = display.Display()
        lo, hi = self.d.display.info.min_keycode, self.d.display.info.max_keycode
        mapping = self.d.get_keyboard_mapping(lo, hi - lo + 1)
        self.per = len(mapping[0])
        self.spare = [lo + i for i, syms in enumerate(mapping) if not any(syms)][-48:]
        if len(self.spare) < 4:
            raise RuntimeError("no spare X keycodes to type with")
        self.used: set[int] = set()
        import atexit

        atexit.register(self.close)

    def close(self) -> None:
        """Give the borrowed keycodes back (they stay mapped between phrases so slow apps can catch up)."""
        for kc in self.used:
            self._map(kc, 0)
        self.used.clear()
        self.d.sync()

    def _keysym(self, ch: str) -> int:
        o = ord(ch)
        if ch == "\n":
            return self.XK.XK_Return
        if ch == "\t":
            return self.XK.XK_Tab
        return o if (0x20 <= o <= 0x7E or 0xA0 <= o <= 0xFF) else 0x01000000 | o

    def _map(self, kc: int, ks: int) -> None:
        self.d.change_keyboard_mapping(kc, [[ks] * self.per])

    def wait_modifiers_released(self, timeout: float = 3.0) -> None:
        """Typing while the user still holds Alt/Ctrl/Shift/Super (e.g. from a hotkey) would fire shortcuts."""
        X = self.X
        held = X.ShiftMask | X.ControlMask | X.Mod1Mask | X.Mod4Mask
        root = self.d.screen().root
        deadline = time.time() + timeout
        while root.query_pointer().mask & held and time.time() < deadline:
            time.sleep(0.03)

    def type(self, text: str) -> None:
        self.wait_modifiers_released()
        i = 0
        while i < len(text):
            if i:
                time.sleep(0.2)  # let clients consume the previous batch before its keycodes are remapped
            batch: dict[int, int] = {}  # keysym -> keycode
            j = i
            while j < len(text):
                ks = self._keysym(text[j])
                if ks not in batch:
                    if len(batch) == len(self.spare):
                        break
                    batch[ks] = self.spare[len(batch)]
                j += 1
            for ks, kc in batch.items():
                self._map(kc, ks)
                self.used.add(kc)
            self.d.sync()
            time.sleep(0.1)  # let clients pick up the new keymap before we press
            for ch in text[i:j]:
                kc = batch[self._keysym(ch)]
                self.xtest.fake_input(self.d, self.X.KeyPress, kc)
                self.xtest.fake_input(self.d, self.X.KeyRelease, kc)
                self.d.sync()
                time.sleep(0.004)
            i = j


class Keyboard:
    MOD_NAMES = ("ctrl", "ctrl_l", "ctrl_r", "alt", "alt_l", "alt_r", "alt_gr",
                 "shift", "shift_l", "shift_r", "cmd", "cmd_l", "cmd_r")

    def __init__(self, hotkey: str | None, on_toggle, backend: str):
        from pynput import keyboard

        self.kb = keyboard
        self.mods = {getattr(keyboard.Key, n) for n in self.MOD_NAMES if hasattr(keyboard.Key, n)}
        self.held: set = set()
        self.backend = "xtest" if backend == "auto" else backend
        self.ctl = keyboard.Controller() if self.backend == "pynput" else None
        self.xt = XTestTyper() if self.backend == "xtest" else None
        self.listener = None
        if hotkey:
            hk = keyboard.HotKey(keyboard.HotKey.parse(hotkey), on_toggle)

            def press(k):
                if k in self.mods:
                    self.held.add(k)
                hk.press(self.listener.canonical(k))

            def release(k):
                self.held.discard(k)
                hk.release(self.listener.canonical(k))

            self.listener = keyboard.Listener(on_press=press, on_release=release)
            self.listener.daemon = True
            self.listener.start()

    def type(self, text: str) -> None:
        # don't type while the user still holds Ctrl/Alt/Shift (e.g. from the hotkey)
        deadline = time.time() + 3
        while self.held and time.time() < deadline:
            time.sleep(0.03)
        if self.backend == "print":
            print(f"    >> {text!r}", flush=True)
        elif self.backend == "xtest":
            self.xt.type(text)
        elif self.backend == "xdotool":
            subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "6", "--", text], check=False)
        else:
            for ch in text:
                self.ctl.type(ch)
                time.sleep(0.004)


# --------------------------------------------------------------------------- main

def load_audio(path: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Whisper dictation into the focused window (OpenVINO).")
    ap.add_argument("-m", "--model", default="small-int8",
                    help="OpenVINO/whisper-<NAME>-ov, e.g. tiny-int8, base-int8, small-int8, medium-int8, "
                         "large-v3-turbo-int8; or a local model dir (default: %(default)s)")
    ap.add_argument("-d", "--device", default="AUTO", help="AUTO, GPU, NPU or CPU (default: %(default)s)")
    ap.add_argument("-l", "--language", default="en,uk",
                    help="allowed languages, comma-separated: one is forced, several = auto-detect among only those, "
                         "'auto' = any language (default: %(default)s)")
    ap.add_argument("--allow-russian", action="store_true",
                    help="don't block Russian-only letters (ыэъё) and words in the output")
    ap.add_argument("--translate", action="store_true", help="translate speech to English instead of transcribing")
    ap.add_argument("--prompt", default=None, help="vocabulary hint, e.g. 'OpenVINO, Kubernetes, Andrii'")
    ap.add_argument("--beams", type=int, default=1, help="beam search width (1 = greedy, fastest)")
    ap.add_argument("--hotkey", default="<alt>+<f6>", help="toggle hotkey, pynput syntax (default: %(default)s)")
    ap.add_argument("--start-on", action="store_true", help="start dictating immediately (default: paused)")
    ap.add_argument("--silence", type=float, default=0.7, help="pause length (s) that ends an utterance")
    ap.add_argument("--max-utterance", type=float, default=20.0, help="force a cut after this many seconds")
    ap.add_argument("--vad-threshold", type=float, default=0.5, help="Silero speech probability threshold")
    ap.add_argument("--typer", default="auto", choices=["auto", "xtest", "pynput", "xdotool", "print"],
                    help="how to emit text; 'print' only prints (default: %(default)s)")
    ap.add_argument("--input", default=None, help="audio input device (name or index, see --list-inputs)")
    ap.add_argument("--list-inputs", action="store_true", help="list audio input devices and exit")
    ap.add_argument("--list-devices", action="store_true", help="list OpenVINO inference devices (CPU/GPU/NPU) and exit")
    ap.add_argument("--file", default=None, help="test mode: feed an audio file instead of the mic (implies --typer print)")
    args = ap.parse_args()

    if args.list_devices:
        import openvino as ov

        core = ov.Core()
        for d in core.available_devices:
            print(f"{d:6s} {core.get_property(d, 'FULL_DEVICE_NAME')}")
        return

    import sounddevice as sd

    if args.list_inputs:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"{i:3d}  {d['name']}  ({d['max_input_channels']} ch, {int(d['default_samplerate'])} Hz)")
        return

    if args.file:
        args.typer, args.start_on, args.hotkey = "print", True, None

    try:
        asr = Transcriber(args.model, args.device, args.language, "translate" if args.translate else "transcribe",
                          args.prompt, args.beams, block_russian=not args.allow_russian)
    except ModelMissing as e:
        sys.exit(str(e))
    seg = Segmenter(args.silence, args.max_utterance, 0.3, args.vad_threshold)

    active = threading.Event()
    if args.start_on:
        active.set()

    def toggle(*_):
        if active.is_set():
            active.clear()
            log("⏸  paused")
            notify("⏸ paused")
        else:
            active.set()
            log("🎙  listening")
            notify("🎙 listening")

    kb = Keyboard(args.hotkey, toggle, args.typer)
    signal.signal(signal.SIGUSR1, toggle)

    last = {"text": "", "t": 0.0}

    def emit(utt: np.ndarray) -> None:
        t0 = time.time()
        context = last["text"] if t0 - last["t"] < 30 else ""
        text = asr(utt, context)
        dt = time.time() - t0
        if not text:
            log(f"   (nothing, {len(utt) / SR:.1f}s audio, {dt:.2f}s)")
            return
        log(f"✍  {text}   [{len(utt) / SR:.1f}s audio → {dt:.2f}s on {asr.device}]")
        kb.type(text + " ")
        last.update(text=text, t=time.time())

    # ---- test mode: stream a file through the same pipeline
    if args.file:
        audio = load_audio(args.file)
        for i in range(0, len(audio), SR // 10):
            for utt in seg.push(audio[i:i + SR // 10]):
                emit(utt)
        for utt in seg.push(np.zeros(SR, dtype=np.float32)):  # trailing silence
            emit(utt)
        if (u := seg.flush()) is not None:
            emit(u)
        return

    # ---- live mode
    q: queue.Queue[np.ndarray] = queue.Queue()

    def on_audio(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    device = int(args.input) if args.input and args.input.isdigit() else args.input
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=SR // 10,
                        device=device, callback=on_audio):
        dev_name = sd.query_devices(device, "input")["name"]
        log(f"mic: {dev_name}   pid: {os.getpid()}   typing via: {kb.backend}")
        if args.hotkey:
            log(f"press {args.hotkey} to start/stop dictation   (or: kill -USR1 {os.getpid()})")
        log("🎙  listening" if active.is_set() else "⏸  paused — focus a text field, press the hotkey, talk")
        was_active = active.is_set()
        try:
            while True:
                try:
                    chunks = [q.get(timeout=0.2)]
                except queue.Empty:
                    chunks = []
                while not q.empty():
                    chunks.append(q.get_nowait())
                is_active = active.is_set()
                if was_active and not is_active:  # just paused: finish what was being said
                    if (u := seg.flush()) is not None:
                        emit(u)
                was_active = is_active
                if not chunks or not is_active:
                    continue
                for utt in seg.push(np.concatenate(chunks)):
                    emit(utt)
        except KeyboardInterrupt:
            print()
            log("bye")


if __name__ == "__main__":
    main()
