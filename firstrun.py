#!/usr/bin/env python3
"""First start: download and set up, per user, what Stenographist doesn't ship. Shows a window with progress.

  1. System packages (apt). Normally already there as the .deb's dependencies. If some are missing (say, a git
     checkout on a fresh machine), the window offers to install them with apt, which asks for your password.
  2. Python libraries: the exact versions in requirements.lock, from PyPI, into
     ~/.local/share/stenographist/venv (about 600 MB).
  3. Intel's GPU driver (compute runtime), if the machine has an Intel GPU: Intel's own release .debs from GitHub,
     unmodified and sha256-checked, unpacked into ~/.local/share/stenographist/gpu-runtime. No root needed, and the
     system's driver is untouched. (Ubuntu 24.04's own, 23.43, is too old for OpenVINO 2026.)

Speech models are never downloaded on their own: afterwards the app opens the model downloader, where you pick
which ones to get (downloader.py).

Runs with the system Python (/usr/bin/python3, which has the GTK bindings). Exits 0 once everything is ready,
1 if cancelled or failed. Without a display, or with --cli, progress goes to the terminal.

  firstrun.py [--force] [--cli]              what the launchers run; returns at once when there's nothing to do
  firstrun.py --cli --gpu-only --dest DIR    setup-gpu.sh: just the GPU driver, into DIR
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import paths

LOCKFILE = paths.ROOT / "requirements.lock"
MARK = ".stenographist-lock"  # copy of requirements.lock inside the venv: exactly these versions are installed

# Ubuntu / Mint packages: GTK bindings for the windows, PortAudio for the mic, evdev for pynput (no pip wheel)
APT = ["python3-venv", "python3-gi", "python3-gi-cairo", "gir1.2-gtk-3.0", "gir1.2-xapp-1.0", "libportaudio2",
       "python3-evdev"]
ELEVATE = ["pkexec"]  # the desktop's own password dialog (polkit); `sudo` in a terminal

CR, IGC = "26.44.40734.8", "2.43.9"  # https://github.com/intel/compute-runtime/releases (IGC as listed there)
_CR = f"https://github.com/intel/compute-runtime/releases/download/{CR}"
_IGC = f"https://github.com/intel/intel-graphics-compiler/releases/download/v{IGC}"
INTEL = {  # file -> (where, sha256)
    f"intel-opencl-icd_{CR}-0_amd64.deb": (_CR, "9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22"),
    f"libze-intel-gpu1_{CR}-0_amd64.deb": (_CR, "9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142"),
    "libigdgmm12_22.10.2_amd64.deb": (_CR, "053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d"),
    f"intel-igc-core-2_{IGC}+23453_amd64.deb": (_IGC, "552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f"),
    f"intel-igc-opencl-2_{IGC}+23453_amd64.deb": (_IGC, "aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6"),
}
ICD_LIB = "usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so"

STEPS = {  # key -> (title, what it is)
    "apt": ("System packages", "installed with apt; asks for your password"),
    "python": ("Python libraries", "about 600 MB from PyPI"),
    "gpu": ("Intel GPU driver", "about 110 MB from Intel's GitHub, unmodified"),
}


class Failed(Exception):
    pass


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- what's missing

def missing_apt() -> list[str]:
    if not shutil.which("dpkg-query"):
        return []  # not a Debian-family system: nothing we can check or install
    r = subprocess.run(["dpkg-query", "-W", "-f=${Package} ${db:Status-Abbrev}\n", *APT],
                       capture_output=True, text=True)
    ok = {line.split()[0] for line in r.stdout.splitlines() if line.split()[1:2] == ["ii"]}
    return [p for p in APT if p not in ok]


def venv_ready() -> bool:
    try:
        return (paths.VENV / "bin" / "python").exists() and \
            (paths.VENV / MARK).read_text() == LOCKFILE.read_text()
    except OSError:
        return False


def intel_gpu() -> bool:
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        try:
            if (card / "device" / "vendor").read_text().strip() == "0x8086" and \
                    (card / "device" / "class").read_text().startswith("0x03"):
                return True
        except OSError:
            pass
    return False


def gpu_ready(dest: Path) -> bool:
    return (dest / "vendors" / "intel.icd").exists() or (dest / "SKIPPED").exists()


def todo(force: bool, gpu_only: bool, dest: Path) -> list[str]:
    if gpu_only:
        return ["gpu"]
    steps = ["apt"] if missing_apt() else []
    if force or not venv_ready():
        steps.append("python")
    if intel_gpu() and (force or not gpu_ready(dest)):
        steps.append("gpu")
    return steps


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- the steps

class Setup:
    """Runs the steps; reports through ui.progress(fraction | None, text) and ui.log(line)."""

    def __init__(self, ui, dest: Path, keep_debs: bool, cli: bool):
        self.ui, self.dest, self.keep_debs, self.cli = ui, dest, keep_debs, cli
        self.cancel = threading.Event()
        self.proc: subprocess.Popen | None = None

    def stop(self) -> None:
        self.cancel.set()
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                pass

    def _check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def _run(self, cmd: list[str], on_line=None) -> int:
        self._check()
        self.ui.log("$ " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     start_new_session=not self.cli, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in self.proc.stdout:
            self.ui.log(line.rstrip())
            if on_line:
                on_line(line.strip())
        rc = self.proc.wait()
        self._check()
        return rc

    def apt(self) -> None:
        missing = missing_apt()
        if not missing:
            return
        self.ui.progress(None, "Installing " + ", ".join(missing) + " (asks for your password)")
        script = "apt-get update && apt-get install -y " + " ".join(missing)
        rc = self._run((["sudo"] if self.cli else ELEVATE) + ["sh", "-c", script],
                       (lambda s: print(s, flush=True)) if self.cli else None)
        if rc in (126, 127) and not self.cli:
            raise Failed("The password dialog was closed, so nothing was installed.")
        still = missing_apt()
        if rc or still:
            raise Failed("apt couldn't install " + ", ".join(still or missing) + " (see Details).")

    def python(self) -> None:
        venv = paths.VENV
        py = venv / "bin" / "python"
        if py.exists() and subprocess.run([str(py), "-c", ""], capture_output=True).returncode != 0:
            self.ui.log(f"{venv} is broken (system Python upgraded?): making a new one")
            shutil.rmtree(venv)
        if not py.exists():
            self.ui.progress(0.0, "Creating the Python environment")
            venv.parent.mkdir(parents=True, exist_ok=True)
            # system site-packages: the GTK bindings come from the system (python3-gi), not from PyPI
            if self._run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)]):
                raise Failed("Couldn't create the Python environment (see Details).")
        want = [line.split("==")[0] for line in LOCKFILE.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        seen: set[str] = set()

        def on_line(s: str) -> None:
            for head in ("Collecting ", "Requirement already satisfied: "):
                if s.startswith(head):
                    name = s[len(head):].split()[0].split("==")[0]
                    seen.add(name.lower())
                    n = min(len(seen), len(want))
                    self.ui.progress(0.9 * n / len(want), f"Getting {name} ({n} of {len(want)})")
            if s.startswith("Downloading ") and ".metadata" not in s:
                self.ui.progress(None, "Downloading " + s.split()[1].split("/")[-1] + " " + " ".join(s.split()[2:]))
            elif s.startswith("Installing collected packages"):
                self.ui.progress(0.92, "Installing (a minute or two)")

        rc = self._run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                        "--progress-bar", "off", "-r", str(LOCKFILE)], on_line)
        if rc:
            raise Failed("pip couldn't install the Python libraries (see Details). Check the connection and retry.")
        (venv / MARK).write_text(LOCKFILE.read_text())
        self.ui.progress(1.0, "Python libraries ready")

    def gpu(self) -> None:
        debs = self.dest / "debs"
        debs.mkdir(parents=True, exist_ok=True)
        for i, (name, (where, want)) in enumerate(INTEL.items()):
            p = debs / name
            if p.exists() and sha256(p) == want:
                self.ui.log(f"{name}: already downloaded, checksum ok")
                continue
            part = p.with_name(name + ".part")
            self.ui.log(f"downloading {where}/{name}")
            with urllib.request.urlopen(f"{where}/{name}", timeout=60) as r, open(part, "wb") as out:
                total, got = int(r.headers.get("Content-Length") or 0), 0
                while chunk := r.read(1 << 20):
                    self._check()
                    out.write(chunk)
                    got += len(chunk)
                    frac = got / total if total else 0
                    self.ui.progress(0.9 * (i + frac) / len(INTEL),
                                     f"Downloading {name} · {got / 1e6:.1f} of {total / 1e6:.1f} MB")
            if sha256(part) != want:
                part.unlink()
                raise Failed(f"{name} doesn't match Intel's published checksum, so it wasn't used.")
            part.rename(p)
        self.ui.progress(0.93, "Unpacking")
        new, root = self.dest / "root.new", self.dest / "root"
        shutil.rmtree(new, ignore_errors=True)
        for name in INTEL:
            if self._run(["dpkg-deb", "-x", str(debs / name), str(new)]):
                raise Failed(f"Couldn't unpack {name} (see Details).")
        shutil.rmtree(root, ignore_errors=True)
        new.rename(root)
        (self.dest / "vendors").mkdir(exist_ok=True)
        (self.dest / "vendors" / "intel.icd").write_text(f"{root / ICD_LIB}\n")
        (self.dest / "SKIPPED").unlink(missing_ok=True)
        if not self.keep_debs:
            shutil.rmtree(debs)
        self.ui.log(f"Intel GPU runtime {CR} unpacked into {self.dest}")
        self.ui.progress(1.0, "GPU driver ready")

    def skip_gpu(self) -> None:
        self.dest.mkdir(parents=True, exist_ok=True)
        (self.dest / "SKIPPED").write_text("GPU driver setup skipped: runs on the CPU. `stenographist --setup` retries.\n")


# --------------------------------------------------------------------------- terminal

class Cli:
    def __init__(self):
        self.frac, self.last = 0.0, 0.0

    def progress(self, frac: float | None, text: str) -> None:
        if frac is not None:
            self.frac = frac
        if time.time() - self.last > 0.5 or frac in (0.0, 1.0):
            self.last = time.time()
            print(f"[{self.frac * 100:3.0f}%] {text}", flush=True)

    def log(self, line: str) -> None:
        pass  # the progress lines are enough on a terminal; pip's own output would drown them


def run_cli(steps: list[str], setup: Setup) -> int:
    for key in steps:
        title, what = STEPS[key]
        print(f"== {title} ({what})", flush=True)
        try:
            getattr(setup, key)()
        except Failed as e:
            print(f"!! {e}", file=sys.stderr)
            return 1
        except (Cancelled, KeyboardInterrupt):
            return 1
        except OSError as e:  # network errors and the like
            print(f"!! {title}: {e}", file=sys.stderr)
            return 1
    return 0


# --------------------------------------------------------------------------- window

def run_gui(steps: list[str], setup_args: tuple) -> int:
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("Pango", "1.0")
    from gi.repository import GLib, Gtk, Pango

    result = {"code": 1}
    win = Gtk.Window(title="Stenographist — first start")
    win.set_default_size(580, -1)
    win.set_position(Gtk.WindowPosition.CENTER)
    win.set_icon_name("audio-input-microphone")
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin=18)
    win.add(box)
    head = Gtk.Label(xalign=0)
    head.set_markup("<b><big>Setting up Stenographist</big></b>")
    box.pack_start(head, False, False, 0)
    intro = Gtk.Label(xalign=0, wrap=True, max_width_chars=70,
                      label="This happens once. Stenographist downloads what it needs instead of shipping it, "
                            "and keeps it in your home folder.")
    box.pack_start(intro, False, False, 0)

    grid = Gtk.Grid(column_spacing=10, row_spacing=4, margin_top=4, margin_bottom=4)
    marks: dict[str, Gtk.Label] = {}
    names: dict[str, Gtk.Label] = {}
    rows = [(k, *STEPS[k]) for k in steps] + [("models", "Speech models", "next: you pick which ones to download")]
    for i, (key, title, what) in enumerate(rows):
        if key == "apt":
            what = "missing: " + ", ".join(missing_apt()) + ". Installing asks for your password"
        marks[key] = Gtk.Label(label="○" if key != "models" else "·", width_chars=2)
        names[key] = Gtk.Label(label=title, xalign=0)
        detail = Gtk.Label(label=what, xalign=0, ellipsize=Pango.EllipsizeMode.END)
        detail.get_style_context().add_class("dim-label")
        grid.attach(marks[key], 0, i, 1, 1)
        grid.attach(names[key], 1, i, 1, 1)
        grid.attach(detail, 2, i, 1, 1)
    box.pack_start(grid, False, False, 0)

    bar = Gtk.ProgressBar(show_text=True)
    box.pack_start(bar, False, False, 0)
    status = Gtk.Label(xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, max_width_chars=70)
    box.pack_start(status, False, False, 0)

    exp = Gtk.Expander(label="Details")
    view = Gtk.TextView(editable=False, monospace=True, wrap_mode=Gtk.WrapMode.CHAR)
    sw = Gtk.ScrolledWindow(min_content_height=120)
    sw.add(view)
    exp.add(sw)
    box.pack_start(exp, True, True, 0)

    buttons = Gtk.Box(spacing=8, halign=Gtk.Align.END)
    b_nogpu = Gtk.Button(label="Continue without GPU")
    b_retry = Gtk.Button(label="Retry")
    b_install = Gtk.Button(label="Install…")
    b_install.get_style_context().add_class("suggested-action")
    b_cancel = Gtk.Button(label="Cancel")
    for b in (b_nogpu, b_retry, b_install, b_cancel):
        buttons.pack_start(b, False, False, 0)
    box.pack_start(buttons, False, False, 0)

    class Ui:  # called from the worker thread
        def progress(self, frac, text):
            GLib.idle_add(_progress, frac, text)

        def log(self, line):
            GLib.idle_add(_log, line)

    def _progress(frac, text):
        if frac is not None:
            bar.set_fraction(frac)
        status.set_text(text)
        return False

    def _log(line):
        buf = view.get_buffer()
        buf.insert(buf.get_end_iter(), line + "\n")
        view.scroll_to_iter(buf.get_end_iter(), 0, False, 0, 0)
        return False

    setup = Setup(Ui(), *setup_args)
    state = {"i": 0, "running": False}

    def set_mark(key, mark, bold=False):
        marks[key].set_text(mark)
        names[key].set_markup(f"<b>{GLib.markup_escape_text(STEPS[key][0])}</b>" if bold
                              else GLib.markup_escape_text(STEPS[key][0]))

    def show_buttons(*shown):
        for b in (b_nogpu, b_retry, b_install, b_cancel):
            b.set_visible(b in shown)

    def finish(code):
        result["code"] = code
        Gtk.main_quit()
        return False

    def next_step():
        if state["i"] >= len(steps):
            bar.set_fraction(1.0)
            status.set_text("Ready. Starting Stenographist…")
            show_buttons()
            GLib.timeout_add(900, finish, 0)
            return False
        key = steps[state["i"]]
        set_mark(key, "●", bold=True)
        bar.set_fraction(0)
        if key == "apt" and not state.get("confirmed"):
            status.set_text("Some system packages are missing. Installing them needs your password.")
            show_buttons(b_install, b_cancel)
            return False
        show_buttons(b_cancel)
        b_cancel.set_label("Cancel")
        state["running"] = True
        threading.Thread(target=work, args=(key,), daemon=True).start()
        return False

    def work(key):
        try:
            getattr(setup, key)()
            GLib.idle_add(step_done, key, None)
        except Cancelled:
            GLib.idle_add(finish, 1)
        except Failed as e:
            GLib.idle_add(step_done, key, str(e))
        except Exception as e:  # network errors and the like
            GLib.idle_add(step_done, key, f"{STEPS[key][0]}: {e}")

    def step_done(key, err):
        state["running"] = False
        if err is None:
            set_mark(key, "✔")
            state["i"] += 1
            state.pop("confirmed", None)
            return next_step()
        set_mark(key, "✖", bold=True)
        status.set_markup(f"<span foreground='#c01c28'>{GLib.markup_escape_text(err)}</span>")
        exp.set_expanded(True)
        b_cancel.set_label("Close")
        show_buttons(*((b_nogpu,) if key == "gpu" else ()), b_retry, b_cancel)
        return False

    def on_install(_b):
        state["confirmed"] = True
        next_step()

    def on_nogpu(_b):
        setup.skip_gpu()
        set_mark("gpu", "–")
        state["i"] += 1
        next_step()

    def on_cancel(*_a):
        if state["running"]:
            status.set_text("Stopping…")
            setup.stop()
            return True
        finish(1)
        return True

    b_install.connect("clicked", on_install)
    b_retry.connect("clicked", lambda _b: next_step())
    b_nogpu.connect("clicked", on_nogpu)
    b_cancel.connect("clicked", on_cancel)
    win.connect("delete-event", on_cancel)
    win.show_all()
    show_buttons(b_cancel)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: (setup.stop(), finish(1), False)[2])
    GLib.idle_add(next_step)
    Gtk.main()
    win.destroy()
    return result["code"]


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="run the steps again even if they look done (repair)")
    ap.add_argument("--cli", action="store_true", help="progress on the terminal, no window")
    ap.add_argument("--gpu-only", action="store_true", help="only the Intel GPU driver")
    ap.add_argument("--dest", help="with --gpu-only: where to put it (default: per user)")
    args = ap.parse_args()
    dest = Path(args.dest).resolve() if args.dest else paths.GPU_RUNTIME
    steps = todo(args.force, args.gpu_only, dest)
    if not steps:
        return 0
    cli = args.cli or not os.environ.get("DISPLAY")

    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(paths.DATA_DIR / "setup.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Stenographist's first-start setup is already running in another window.", file=sys.stderr)
        return 1

    setup_args = (dest, bool(args.dest), cli)
    if cli:
        return run_cli(steps, Setup(Cli(), *setup_args))
    return run_gui(steps, setup_args)


if __name__ == "__main__":
    sys.exit(main())
