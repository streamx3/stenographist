#!/usr/bin/env python3
"""Stenographist — speech models: pick what to download, see the total size, checked against free disk space.

Nothing is downloaded unless you choose it here: the app never fetches a model on its own. The models are
OpenVINO's ready-converted Whisper models on Hugging Face (huggingface.co/OpenVINO), pinned to the repository's
current commit. Every file is checked against the size and hash Hugging Face publishes for it (sha256 for the
weights, git's blob hash for the small files) before the model can be used. Files go to
<models>/whisper-NAME-ov.part/, renamed to whisper-NAME-ov only once everything checks out, so a stopped
download resumes where it left off and a half-downloaded model is never mistaken for a usable one.

Standard library only, plus GTK for the window, so it also runs with the system Python.

  downloader.py                  window
  downloader.py --select NAME    window with NAME ticked (picking a missing model in the tray menu does this)
  downloader.py --list           terminal: models, sizes, what's downloaded, free disk space
  downloader.py --get NAME ...   terminal: download them (after the same disk-space check)
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import paths
from paths import MODELS_DIR, have_model, model_dir

# Multilingual models only: the .en and distil-whisper variants can't do Ukrainian. Timings: Core Ultra 5 125U.
CATALOG = [
    ("tiny-int8", "fastest, many mistakes · Compare uses it to detect the language"),
    ("base-int8", "fast, rough · Compare uses it to detect the language"),
    ("small-int8", "recommended: about 1.5 s a phrase on the CPU"),
    ("small-fp16", "small for the GPU (not faster than the CPU here)"),
    ("medium-int8", "better Ukrainian, about 6 s a phrase"),
    ("large-v3-turbo-int8", "accurate, about 8 s a phrase on the CPU (garbage on this GPU driver)"),
    ("large-v3-turbo-fp16", "most accurate, 7–11 s a phrase on the GPU"),
]
SPARE = 1_000_000_000  # keep 1 GB free beyond the download: the compiled-model cache needs room too
HF = "https://huggingface.co"
UA = {"User-Agent": "stenographist-downloader/1"}


class Failed(Exception):
    pass


class Cancelled(Exception):
    pass


@dataclass
class File:
    path: str
    size: int
    sha256: str | None  # large (LFS) files
    blob: str | None    # small files: git blob sha1


@dataclass
class Info:
    name: str
    repo: str
    rev: str
    files: list[File]

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def disk_size(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def part_dir(name: str) -> Path:
    d = model_dir(name)
    return d.with_name(d.name + ".part")


# --------------------------------------------------------------------------- what's on Hugging Face

def fetch_info(name: str) -> Info:
    repo = f"OpenVINO/whisper-{name}-ov"
    req = urllib.request.Request(f"{HF}/api/models/{repo}?blobs=true", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    files = [File(s["rfilename"], int(s["size"]), (s.get("lfs") or {}).get("sha256"), s.get("blobId"))
             for s in d["siblings"]
             if not any(part.startswith(".") for part in s["rfilename"].split("/"))]  # .gitattributes, checkpoints
    if not any(f.path == "openvino_encoder_model.xml" for f in files):
        raise Failed(f"{repo} doesn't look like an OpenVINO Whisper model")
    return Info(name, repo, d["sha"], files)


def fetch_all(names: list[str]) -> dict[str, Info | Exception]:
    def one(n):
        try:
            return fetch_info(n)
        except Exception as e:  # noqa: BLE001  (network errors, 404s)
            return e
    with ThreadPoolExecutor(4) as ex:
        return dict(zip(names, ex.map(one, names)))


# --------------------------------------------------------------------------- disk

def have_bytes(info: Info) -> int:
    """Bytes already in the .part folder from a stopped download."""
    part, n = part_dir(info.name), 0
    for f in info.files:
        p = part / f.path
        if p.exists():
            n += min(p.stat().st_size, f.size)
    return n


def needed(infos: list[Info]) -> int:
    return sum(i.size - have_bytes(i) for i in infos)


def free_space() -> int:
    p = MODELS_DIR
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def space_problem(need: int) -> str | None:
    free = free_space()
    if need + SPARE > free:
        return f"Not enough disk space: needs {gb(need)} plus {gb(SPARE)} spare, but only {gb(free)} is free."
    return None


# --------------------------------------------------------------------------- download

def verify(p: Path, f: File) -> bool:
    if p.stat().st_size != f.size:
        return False
    if f.sha256:
        h, want = hashlib.sha256(), f.sha256
    elif f.blob:
        h, want = hashlib.sha1(b"blob %d\0" % f.size), f.blob
    else:
        return True
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest() == want


def download(info: Info, progress, cancel: threading.Event) -> None:
    """progress(bytes done, bytes total, text). Resumes from the .part folder; renames it when all files verify."""
    part, total, done = part_dir(info.name), info.size, 0
    t0, fresh = time.time(), 0
    for f in info.files:
        dest = part / f.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = dest.stat().st_size if dest.exists() else 0
        if size == f.size:
            progress(done, total, f"{info.name}: checking {f.path}")
            if verify(dest, f):
                done += f.size
                continue
            size = 0
        if size > f.size:
            size = 0
        url = f"{HF}/{info.repo}/resolve/{info.rev}/{urllib.parse.quote(f.path)}"
        req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={size}-"} if size else {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            if size and r.status != 206:  # server ignored the range: start the file over
                size = 0
            with open(dest, "ab" if size else "wb") as out:
                got = size
                while chunk := r.read(1 << 20):
                    if cancel.is_set():
                        raise Cancelled()
                    out.write(chunk)
                    got += len(chunk)
                    fresh += len(chunk)
                    rate = fresh / max(time.time() - t0, 0.1)
                    left = (total - done - got) / rate
                    progress(done + got, total, f"{info.name} · {gb(done + got)} of {gb(total)} · "
                                                f"{rate / 1e6:.1f} MB/s · {hms(left)} left")
        progress(done + f.size, total, f"{info.name}: checking {f.path}")
        if not verify(dest, f):
            dest.unlink()
            raise Failed(f"{info.name}: {f.path} doesn't match the checksum Hugging Face publishes, so it was "
                         "deleted. Try again.")
        done += f.size
    final = model_dir(info.name)
    if final.exists():  # an older, incomplete copy (no encoder file): replace it
        shutil.rmtree(final)
    part.rename(final)
    progress(total, total, f"{info.name} downloaded")


def take_lock():
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(paths.DATA_DIR / "download.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    return lock


# --------------------------------------------------------------------------- terminal

def cli_list() -> int:
    names = [n for n, _ in CATALOG]
    infos = fetch_all(names)
    for n, note in CATALOG:
        i = infos[n]
        size = gb(i.size) if isinstance(i, Info) else "?"
        state = "downloaded" if have_model(n) else \
            f"partly ({gb(have_bytes(i))})" if isinstance(i, Info) and have_bytes(i) else ""
        print(f"{n:22s} {size:>8s}  {state:16s} {note}")
    for n, i in infos.items():
        if isinstance(i, Exception):
            print(f"! {n}: couldn't get its size from Hugging Face: {i}", file=sys.stderr)
    print(f"\nmodels folder: {MODELS_DIR} · {gb(free_space())} free")
    return 0


def cli_get(names: list[str]) -> int:
    todo = [n for n in dict.fromkeys(names) if not have_model(n)]
    for n in set(names) - set(todo):
        print(f"{n}: already downloaded")
    if not todo:
        return 0
    infos = fetch_all(todo)
    bad = {n: e for n, e in infos.items() if isinstance(e, Exception)}
    for n, e in bad.items():
        print(f"! {n}: {e}", file=sys.stderr)
    if bad:
        return 1
    need = needed(list(infos.values()))
    if problem := space_problem(need):
        print(f"! {problem}", file=sys.stderr)
        return 1
    print(f"downloading {', '.join(todo)}: {gb(need)} · {gb(free_space())} free")
    lock = take_lock()  # noqa: F841  (held until we return)
    if lock is None:
        print("! the model download window is already open", file=sys.stderr)
        return 1
    last = [0.0]

    def progress(d, t, text):
        if time.time() - last[0] > 1 or d == t:
            last[0] = time.time()
            print(f"[{d / t * 100:3.0f}%] {text}", flush=True)
    try:
        for n in todo:
            download(infos[n], progress, threading.Event())
    except (Failed, OSError) as e:
        print(f"! {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped; it resumes from here next time", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- window

def run_window(select: list[str]) -> int:
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("Pango", "1.0")
    from gi.repository import GLib, Gtk, Pango

    if (lock := take_lock()) is None:
        d = Gtk.MessageDialog(message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.OK,
                              text="Stenographist — speech models")
        d.format_secondary_text("The model download window is already open.")
        d.set_position(Gtk.WindowPosition.CENTER)
        d.run()
        return 1

    win = Gtk.Window(title="Stenographist — speech models")
    win.set_default_size(760, -1)
    win.set_position(Gtk.WindowPosition.CENTER)
    win.set_icon_name("audio-input-microphone")
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin=18)
    win.add(box)
    head = Gtk.Label(xalign=0)
    head.set_markup("<b><big>Speech models</big></b>")
    box.pack_start(head, False, False, 0)
    box.pack_start(Gtk.Label(
        xalign=0, wrap=True, max_width_chars=90,
        label="Tick the models you want, then press Download. Nothing is downloaded until you do. They are "
              "OpenVINO's converted Whisper models from Hugging Face, and every file is checked against the "
              "checksum published there."), False, False, 0)
    where = Gtk.Label(xalign=0, label=f"Saved in {MODELS_DIR}", ellipsize=Pango.EllipsizeMode.MIDDLE)
    where.get_style_context().add_class("dim-label")
    box.pack_start(where, False, False, 0)

    grid = Gtk.Grid(column_spacing=14, row_spacing=6, margin_top=4, margin_bottom=4)
    checks: dict[str, Gtk.CheckButton] = {}
    sizes: dict[str, Gtk.Label] = {}
    states: dict[str, Gtk.Label] = {}
    for row, (name, note) in enumerate(CATALOG):
        checks[name] = Gtk.CheckButton(label=name)
        checks[name].set_active(name in select)
        n = Gtk.Label(label=note, xalign=0, ellipsize=Pango.EllipsizeMode.END, hexpand=True, tooltip_text=note)
        n.get_style_context().add_class("dim-label")
        sizes[name] = Gtk.Label(label="…", xalign=1, width_chars=8)
        states[name] = Gtk.Label(xalign=0, width_chars=18)
        for col, w in enumerate((checks[name], n, sizes[name], states[name])):
            grid.attach(w, col, row, 1, 1)
    box.pack_start(grid, False, False, 0)

    summary = Gtk.Label(xalign=0, wrap=True, max_width_chars=90)
    box.pack_start(summary, False, False, 0)
    bar = Gtk.ProgressBar(show_text=True, no_show_all=True)
    box.pack_start(bar, False, False, 0)
    status = Gtk.Label(xalign=0, wrap=True, max_width_chars=90, wrap_mode=Pango.WrapMode.WORD_CHAR)
    box.pack_start(status, False, False, 0)

    buttons = Gtk.Box(spacing=8, halign=Gtk.Align.END, margin_top=6)
    b_recheck = Gtk.Button(label="Check sizes again", no_show_all=True)
    b_download = Gtk.Button(label="Download")
    b_download.get_style_context().add_class("suggested-action")
    b_close = Gtk.Button(label="Close")
    for b in (b_recheck, b_download, b_close):
        buttons.pack_start(b, False, False, 0)
    box.pack_start(buttons, False, False, 0)

    st = {"infos": {}, "fetching": True, "busy": False, "cancel": threading.Event()}

    def red(text):
        return f"<span foreground='#c01c28'>{GLib.markup_escape_text(text)}</span>"

    def refresh(*_a):
        infos = st["infos"]
        for name, _ in CATALOG:
            i = infos.get(name)
            sizes[name].set_text(gb(i.size) if isinstance(i, Info) else "…" if st["fetching"] else "?")
            if have_model(name):
                sizes[name].set_text(gb(disk_size(model_dir(name))))
                checks[name].set_active(False)
                checks[name].set_sensitive(False)
                states[name].set_markup("<span foreground='#26a269'>✔ downloaded</span>")
            else:
                checks[name].set_sensitive(not st["busy"])
                part = have_bytes(i) if isinstance(i, Info) else 0
                states[name].set_text(f"partly: {gb(part)}" if part else "")
        if st["busy"]:
            return
        chosen = [n for n, cb in checks.items() if cb.get_active() and cb.get_sensitive()]
        errors = [n for n in chosen if isinstance(infos.get(n), Exception)]
        b_recheck.set_visible(any(isinstance(i, Exception) for i in infos.values()))
        ok = False
        if not chosen:
            summary.set_text("Nothing selected." + ("" if any(have_model(n) for n, _ in CATALOG)
                                                     else " Stenographist needs at least one model; small-int8 "
                                                          "is a good start."))
        elif st["fetching"] and any(n not in infos for n in chosen):
            summary.set_text("Checking sizes on Hugging Face…")
        elif errors:
            summary.set_markup(red(f"Couldn't get {', '.join(errors)} from Hugging Face: {infos[errors[0]]}"))
        else:
            need = needed([infos[n] for n in chosen])
            if problem := space_problem(need):
                summary.set_markup(red(problem))
            else:
                summary.set_text(f"{len(chosen)} model{'s' * (len(chosen) > 1)} · {gb(need)} to download · "
                                 f"{gb(free_space())} free on disk")
                ok = True
        b_download.set_sensitive(ok)

    def fetch():
        st["fetching"] = True
        missing = [n for n, _ in CATALOG if not have_model(n)]
        st["infos"].update(fetch_all(missing))
        st["fetching"] = False
        GLib.idle_add(refresh)

    def set_busy(busy):
        st["busy"] = busy
        b_download.set_sensitive(not busy)
        b_close.set_label("Stop" if busy else "Close")
        if busy:
            bar.show()

    def on_download(_b):
        chosen = [n for n, _ in CATALOG if checks[n].get_active() and checks[n].get_sensitive()]
        infos = [st["infos"][n] for n in chosen]
        if problem := space_problem(needed(infos)):  # check again right before starting
            summary.set_markup(red(problem))
            return
        total = sum(i.size for i in infos)
        st["cancel"].clear()
        set_busy(True)
        refresh()
        summary.set_text(f"Downloading {', '.join(chosen)} ({gb(needed(infos))})")

        def work():
            base = 0
            try:
                for i in infos:
                    def progress(d, t, text, base=base):
                        GLib.idle_add(show_progress, (base + d) / total, text)
                    download(i, progress, st["cancel"])
                    base += i.size
                    GLib.idle_add(refresh)
                GLib.idle_add(finished, f"Done: {', '.join(chosen)} downloaded and checked.", False)
            except Cancelled:
                GLib.idle_add(finished, "Stopped. What was downloaded so far is kept and resumes next time.", False)
            except Exception as e:  # noqa: BLE001  (network, disk full, checksum)
                GLib.idle_add(finished, str(e), True)
        threading.Thread(target=work, daemon=True).start()

    def show_progress(frac, text):
        bar.set_fraction(min(frac, 1.0))
        status.set_text(text)
        return False

    def finished(text, is_error):
        set_busy(False)
        status.set_markup(red(text) if is_error else GLib.markup_escape_text(text))
        refresh()
        return False

    def on_close(*_a):
        if st["busy"]:
            st["cancel"].set()
            status.set_text("Stopping…")
            return True
        Gtk.main_quit()
        return True

    def on_recheck(_b):
        st["infos"] = {}
        refresh()
        threading.Thread(target=fetch, daemon=True).start()

    for cb in checks.values():
        cb.connect("toggled", refresh)
    b_download.connect("clicked", on_download)
    b_close.connect("clicked", on_close)
    b_recheck.connect("clicked", on_recheck)
    win.connect("delete-event", on_close)
    refresh()
    win.show_all()
    threading.Thread(target=fetch, daemon=True).start()
    Gtk.main()
    lock.close()
    return 0 if any(have_model(n) for n, _ in CATALOG) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--select", action="append", default=[], metavar="NAME", help="window: tick this model")
    ap.add_argument("--list", action="store_true", help="terminal: list models, sizes and what's downloaded")
    ap.add_argument("--get", nargs="+", metavar="NAME", help="terminal: download these models")
    args = ap.parse_args()
    if args.list:
        return cli_list()
    if args.get:
        return cli_get(args.get)
    return run_window(args.select)


if __name__ == "__main__":
    sys.exit(main())
