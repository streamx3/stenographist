#!/usr/bin/env python3
"""Stenographist — Tuning: record, correct and score your clips to find the model that hears you best.

Three tabs, no command line needed:
  1 Record   saving on/off, how many clips, which reading-script sentences are recorded (ticks off live)
  2 Review   listen to each clip, fix the text, Save & next (Enter)
  3 Compare  tick models, Run: live progress, then a table of error rates (lower is better)

  .venv/bin/python tools/tuning_gui.py [clips_dir] [--no-play]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango  # noqa: E402

import tuning  # noqa: E402

from paths import CONFIG, LOCK, MODELS_DIR, ROOT, have_model, legacy_running, migrate  # noqa: E402
DEFAULT_MODELS = {"small-int8", "small-uk-cv17-int8", "small-uk-kse-int8", "small-uk-vumenira-int8",
                  "large-v3-turbo-int8"}
SPEED = (("large-v3-turbo", "slow, ~8 s a clip"), ("medium", "~6 s a clip"), ("small", "~1.5 s a clip"),
         ("base", "fast, rough"), ("tiny", "fast, rough"))
GOAL = 35       # ~20 of your own phrases + the 15 script sentences
MATCH = 0.6     # how close a clip must be to a script sentence to count as that sentence
GREEN, RED, ORANGE, GREY = "#2ec27e", "#e01b24", "#e66100", "#9a9996"
RESULTS = "compare-last.json"

CSS = b"""
.big { font-size: 13pt; }
.typed { color: #77767b; font-style: italic; }
.warn { background-color: #fdf0c8; color: #3d3846; padding: 6px 10px; border-radius: 6px; }
"""


def app_pid() -> int | None:
    """pid of the running Stenographist, if any (it keeps its pid in a lock file)."""
    try:
        pid = int(LOCK.read_text().strip())
        return pid if b"gui.py" in Path(f"/proc/{pid}/cmdline").read_bytes() else None
    except (OSError, ValueError):
        return None


def read_cfg() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def set_saving(on: bool) -> None:
    cfg = read_cfg()
    cfg["save_clips"] = on
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    pid = app_pid()
    if pid:
        os.kill(pid, signal.SIGHUP)  # the app re-reads its config; the model stays loaded


def mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def esc(s: str) -> str:
    return GLib.markup_escape_text(s)


def dot(colour: str, text: str) -> str:
    return f'<span foreground="{colour}">●</span> {esc(text)}'


def pct(x) -> str:
    return f"{x:.1%}" if x is not None else "–"


def secs(x) -> str:
    return f"{x:.2f}" if x is not None else "–"


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


def available_models() -> list[str]:
    found = [d.name[len("whisper-"):-len("-ov")] for d in sorted(MODELS_DIR.glob("whisper-*-ov"))
             if (d / "openvino_encoder_model.xml").exists()]
    order = {m: i for i, m in enumerate(("small-int8", "small-uk-cv17-int8", "small-uk-kse-int8",
                                         "small-uk-vumenira-int8", "large-v3-turbo-int8"))}
    return sorted(found, key=lambda m: (order.get(m, 99), m))


def speed_hint(m: str) -> str:
    return next((hint for key, hint in SPEED if m.startswith(key)), "")


def clip_time(name: str) -> str:
    """'20261215-153102-123.wav' -> '15:31:02'."""
    n = name.split(".")[0]
    return f"{n[9:11]}:{n[11:13]}:{n[13:15]}" if len(n) >= 15 and n[8] == "-" else n


class TuningWindow(Gtk.Window):
    def __init__(self, clips: Path, play: bool):
        super().__init__(title="Stenographist — Tuning")
        self.set_default_size(1000, 680)
        self.set_icon_name("audio-input-microphone")
        prov = Gtk.CssProvider()
        prov.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), prov,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.clips = clips
        self.play_enabled = play
        self.script = tuning.script_lines()
        self.rows: list[dict] = []
        self.refs: dict = {}
        self.current: str | None = None   # clip shown in the editor
        self.proc: subprocess.Popen | None = None
        self.results: dict | None = None
        self._sig = None
        self._quiet = False               # set while updating widgets from code (don't react to it)
        self._playing = False
        self._play_timer = 0
        self._sd = None

        self.nb = Gtk.Notebook()
        self.add(self.nb)
        self.tabs = []
        for title, page in (("1 · Record", self._record_page()), ("2 · Review", self._review_page()),
                            ("3 · Compare", self._compare_page())):
            label = Gtk.Label(label=title)
            page.set_border_width(12)
            self.nb.append_page(page, label)
            self.tabs.append(label)
        self.connect("destroy", self._on_destroy)
        self._load_results()
        self.refresh(force=True)
        GLib.timeout_add(1500, lambda: (self.refresh(), True)[1])  # picks up new clips while you record

    # ------------------------------------------------------------------ tab 1: record
    def _record_page(self) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        grid = Gtk.Grid(column_spacing=14, row_spacing=8)
        self.app_state = Gtk.Label(xalign=0)
        self.save_switch = Gtk.Switch(valign=Gtk.Align.CENTER)
        self.save_switch.connect("notify::active", self._on_save_switch)
        self.save_state = Gtk.Label(xalign=0)
        grid.attach(Gtk.Label(label="Stenographist", xalign=0), 0, 0, 1, 1)
        grid.attach(self.app_state, 1, 0, 2, 1)
        grid.attach(Gtk.Label(label="Save recordings", xalign=0), 0, 1, 1, 1)
        grid.attach(self.save_switch, 1, 1, 1, 1)
        grid.attach(self.save_state, 2, 1, 1, 1)
        box.pack_start(grid, False, False, 0)

        self.rec_bar = Gtk.ProgressBar(show_text=True)
        box.pack_start(self.rec_bar, False, False, 0)
        hint = Gtk.Label(xalign=0, wrap=True)
        hint.set_markup("Click into any text field (a text editor is fine), press <b>Alt+F6</b> and talk. "
                        "Say about 20 things the way you normally dictate, and read the sentences below "
                        "<b>one at a time, with a short pause after each</b>. They tick off as they're recorded.")
        box.pack_start(hint, False, False, 0)
        self.script_head = Gtk.Label(xalign=0)
        box.pack_start(self.script_head, False, False, 0)
        lb = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.script_marks = []
        for s in self.script:
            row = Gtk.Box(spacing=12)
            row.set_border_width(4)
            mark = Gtk.Label()
            text = Gtk.Label(xalign=0, wrap=True, selectable=True)
            text.set_markup(f'<span size="large">{esc(s)}</span>')
            row.pack_start(mark, False, False, 0)
            row.pack_start(text, True, True, 0)
            lb.add(row)
            self.script_marks.append(mark)
        sw = Gtk.ScrolledWindow()
        sw.add(lb)
        box.pack_start(sw, True, True, 0)
        btn = Gtk.Button(label="Open clips folder")
        btn.connect("clicked", lambda *_: self._open_folder())
        bb = Gtk.Box(spacing=8)
        bb.pack_start(btn, False, False, 0)
        box.pack_start(bb, False, False, 0)
        return box

    def _on_save_switch(self, sw, _param) -> None:
        if not self._quiet:
            set_saving(sw.get_active())
            self.refresh(force=True)

    def _open_folder(self) -> None:
        self.clips.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["xdg-open", str(self.clips)])

    def _update_record(self) -> None:
        running = app_pid() is not None
        self.app_state.set_markup(dot(GREEN, "running") if running else
                                  dot(GREY, "not running: start it from the menu to record"))
        saving = bool(read_cfg().get("save_clips"))
        self._quiet = True
        self.save_switch.set_active(saving)
        self._quiet = False
        self.save_state.set_markup(dot(GREEN, "on: every phrase you dictate is kept") if saving else
                                   dot(ORANGE, "off: switch on to record clips"))
        n = len(self.rows)
        minutes = sum(r["secs"] for r in self.rows) / 60
        self.rec_bar.set_fraction(min(n / GOAL, 1))
        self.rec_bar.set_text(f"{n} clips saved · {minutes:.1f} min of speech · about {GOAL} is plenty")
        read = set()
        for r in self.rows:
            if self.refs.get(r["name"], ("", ""))[0] == "skip":
                continue
            if r["match_score"] >= MATCH:
                read.add(r["match"])
            status, ref = self.refs.get(r["name"], ("", ""))
            if status == "ok" and ref in self.script:  # typed badly, but your correction is a script sentence
                read.add(ref)
        for s, mark in zip(self.script, self.script_marks):
            mark.set_markup(f'<span foreground="{GREEN}" size="large">✔</span>' if s in read else
                            f'<span foreground="{GREY}" size="large">○</span>')
        self.script_head.set_markup(f"<b>Reading script: {len(read & set(self.script))} of {len(self.script)} "
                                    "recorded</b>")

    # ------------------------------------------------------------------ tab 2: review
    def _review_page(self) -> Gtk.Box:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.rev_bar = Gtk.ProgressBar(show_text=True)
        outer.pack_start(self.rev_bar, False, False, 0)
        self.rev_warn = Gtk.Label(xalign=0, wrap=True)
        self.rev_warn.get_style_context().add_class("warn")
        self.rev_warn.set_no_show_all(True)
        outer.pack_start(self.rev_warn, False, False, 0)

        paned = Gtk.Paned()
        outer.pack_start(paned, True, True, 0)
        self.clip_list = Gtk.ListBox()
        self.clip_list.connect("row-selected", self._on_clip_selected)
        self.clip_sw = Gtk.ScrolledWindow()
        self.clip_sw.set_size_request(340, -1)
        self.clip_sw.add(self.clip_list)
        paned.pack1(self.clip_sw, False, False)

        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        right.set_border_width(8)
        paned.pack2(right, True, False)
        self.clip_head = Gtk.Label(xalign=0, wrap=True)
        right.pack_start(self.clip_head, False, False, 0)
        right.pack_start(Gtk.Label(label="What was typed:", xalign=0), False, False, 0)
        self.typed = Gtk.Label(xalign=0, wrap=True, selectable=True)
        for c in ("big", "typed"):
            self.typed.get_style_context().add_class(c)
        right.pack_start(self.typed, False, False, 0)
        right.pack_start(Gtk.Label(label="What you actually said (fix it, then Enter = save & next):", xalign=0),
                         False, False, 6)
        self.editor = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, left_margin=6, right_margin=6,
                                   top_margin=4, bottom_margin=4)
        self.editor.get_style_context().add_class("big")
        self.editor.connect("key-press-event", self._editor_key)
        esw = Gtk.ScrolledWindow()
        esw.set_shadow_type(Gtk.ShadowType.IN)
        esw.set_min_content_height(96)
        esw.add(self.editor)
        right.pack_start(esw, False, False, 0)
        self.src = Gtk.Label(xalign=0)
        right.pack_start(self.src, False, False, 0)

        def btn(label, cb, tip=None, style=None):
            b = Gtk.Button.new_with_mnemonic(label)
            b.connect("clicked", lambda *_: cb())
            if tip:
                b.set_tooltip_text(tip)
            if style:
                b.get_style_context().add_class(style)
            return b

        row1 = Gtk.Box(spacing=8)
        self.play_btn = btn("▶ _Play", self._toggle_play, "play the clip (Alt+P)")
        self.autoplay = Gtk.CheckButton(label="play each clip automatically")
        self.autoplay.set_active(self.play_enabled)
        self.autoplay.set_sensitive(self.play_enabled)
        if not self.play_enabled:
            self.play_btn.set_sensitive(False)
            self.play_btn.set_tooltip_text("playback is off (--no-play)")
        self.use_typed = btn("Use _typed text", lambda: self._set_editor(self._row()["typed"]))
        self.use_script = btn("Use _script sentence", lambda: self._set_editor(self._row()["match"]))
        for w in (self.play_btn, self.use_typed, self.use_script):
            row1.pack_start(w, False, False, 0)
        row1.pack_end(self.autoplay, False, False, 0)
        right.pack_start(row1, False, False, 4)

        row2 = Gtk.Box(spacing=8)
        self.save_btn = btn("✔ _Save & next", self._save_next, "save this text as what you said (Enter)",
                            "suggested-action")
        self.drop_btn = btn("✖ _Drop clip", self._drop, "leave this clip out: noise, cut off, not speech (Alt+D)",
                            "destructive-action")
        self.skip_btn = btn("S_kip for now", self._goto_next, "come back to it later (Alt+K)")
        self.unmark_btn = btn("_Undo review", self._unmark, "mark this clip as not reviewed again")
        for w in (self.save_btn, self.drop_btn, self.skip_btn):
            row2.pack_start(w, False, False, 0)
        row2.pack_end(self.unmark_btn, False, False, 0)
        right.pack_start(row2, False, False, 0)
        self.rev_done = Gtk.Label(xalign=0, wrap=True)
        right.pack_start(self.rev_done, False, False, 12)
        self.detail_widgets = [self.typed, esw, self.src, row1, row2]
        return outer

    def _row(self) -> dict:
        return next(r for r in self.rows if r["name"] == self.current)

    def _suggest(self, r: dict) -> tuple[str, str]:
        status, old = self.refs.get(r["name"], ("", ""))
        if status == "ok":
            return old, "your saved correction"
        if r["match_score"] >= MATCH:
            return r["match"], f"the reading script ({r['match_score']:.0%} match)"
        return r["typed"], "what was typed"

    def _editor_text(self) -> str:
        b = self.editor.get_buffer()
        return b.get_text(b.get_start_iter(), b.get_end_iter(), False)

    def _set_editor(self, text: str) -> None:
        b = self.editor.get_buffer()
        b.set_text(text)
        b.place_cursor(b.get_end_iter())
        self.editor.grab_focus()

    def _editor_key(self, _w, ev) -> bool:
        if ev.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not ev.state & Gdk.ModifierType.SHIFT_MASK:
            self._save_next()
            return True
        return False

    def _status_mark(self, name: str) -> str:
        status = self.refs.get(name, ("", ""))[0]
        if status == "ok":
            return f'<span foreground="{GREEN}">✔</span>'
        if status == "skip":
            return f'<span foreground="{RED}">✖</span>'
        return f'<span foreground="{ORANGE}">●</span>'

    def _update_review(self) -> None:
        self._quiet = True
        for child in self.clip_list.get_children():
            self.clip_list.remove(child)
        for r in self.rows:
            row = Gtk.ListBoxRow()
            row.clip = r["name"]
            box = Gtk.Box(spacing=8)
            box.set_border_width(4)
            mark = Gtk.Label()
            mark.set_markup(self._status_mark(r["name"]))
            when = Gtk.Label(xalign=0, width_chars=15)
            when.set_markup(f'<span foreground="{GREY}">{esc(clip_time(r["name"]))}  {r["secs"]:4.1f}s</span>')
            text = Gtk.Label(label=r["typed"] or "(nothing typed)", xalign=0)
            text.set_ellipsize(Pango.EllipsizeMode.END)
            box.pack_start(mark, False, False, 0)
            box.pack_start(when, False, False, 0)
            box.pack_start(text, True, True, 0)
            row.add(box)
            self.clip_list.add(row)
            if r["name"] == self.current:
                self.clip_list.select_row(row)
        self.clip_list.show_all()
        self._quiet = False

        n = len(self.rows)
        ok = sum(self.refs.get(r["name"], ("",))[0] == "ok" for r in self.rows)
        dropped = sum(self.refs.get(r["name"], ("",))[0] == "skip" for r in self.rows)
        self.rev_bar.set_fraction((ok + dropped) / n if n else 0)
        self.rev_bar.set_text(f"{ok + dropped} of {n} reviewed · {ok} corrected · {dropped} dropped" if n else
                              "no clips yet: record some in 1 · Record")
        if app_pid() and self.play_enabled:
            self.rev_warn.set_text("⚠ Stenographist is running. Pause dictation (Alt+F6) or use headphones while "
                                   "clips play, or the playback gets typed in here.")
            self.rev_warn.show()
        else:
            self.rev_warn.hide()
        if self.current not in {r["name"] for r in self.rows}:
            self.current = None
            todo = [r["name"] for r in self.rows if r["name"] not in self.refs]
            if todo:
                self._select(todo[0])
            else:
                self._show_detail(None)

    def _on_clip_selected(self, _lb, row) -> None:
        if not self._quiet and row is not None:
            self._show_detail(row.clip)

    def apply_detail_visibility(self) -> None:
        for w in self.detail_widgets:
            w.set_visible(self.current is not None)
        self.unmark_btn.set_visible(self.current is not None and self.current in self.refs)

    def _show_detail(self, name: str | None) -> None:
        self._stop_play()
        self.current = name
        self.apply_detail_visibility()
        n = len(self.rows)
        todo = sum(r["name"] not in self.refs for r in self.rows)
        if name is None:
            self.clip_head.set_markup("")
            self.rev_done.set_markup("<b>All clips reviewed.</b> Go to <b>3 · Compare</b> and press Run." if n and
                                     not todo else "Pick a clip on the left." if n else "")
            return
        self.rev_done.set_text("")
        r = self._row()
        pos = [x["name"] for x in self.rows].index(name) + 1
        status = {"ok": "corrected", "skip": "dropped"}.get(self.refs.get(name, ("",))[0], "not reviewed yet")
        self.clip_head.set_markup(f"<b>Clip {pos} of {n}</b> · {r['secs']:.1f} s · detected {esc(r['lang'] or '?')} "
                                  f"· typed by {esc(r['model'] or '?')} · <i>{status}</i>")
        self.typed.set_text(r["typed"] or "(nothing typed)")
        text, source = self._suggest(r)
        self._set_editor(text)
        self.src.set_markup(f'<span foreground="{GREY}">pre-filled from {esc(source)}</span>')
        self.use_script.set_sensitive(r["match_score"] >= MATCH)
        self.use_script.set_tooltip_text(r["match"] if r["match_score"] >= MATCH else "no matching script sentence")
        if self.autoplay.get_active() and self.nb.get_current_page() == 1:  # only while you're on Review
            self._toggle_play()

    def _select(self, name: str) -> None:
        for row in self.clip_list.get_children():
            if row.clip == name:
                self.clip_list.select_row(row)  # -> _show_detail

                def scroll():  # after layout, once the (rebuilt) rows have their positions
                    adj = self.clip_sw.get_vadjustment()
                    a = row.get_allocation()
                    if a.y >= 0 and (a.y < adj.get_value() or a.y + a.height > adj.get_value() + adj.get_page_size()):
                        adj.set_value(max(a.y - adj.get_page_size() / 3, 0))
                    return False
                GLib.timeout_add(60, scroll)
                return

    def _save_refs(self) -> None:
        tuning.write_refs(self.clips, self.refs)
        self.refresh(force=True)

    def _save_next(self) -> None:
        if not self.current:
            return
        text = " ".join(self._editor_text().split())
        if not text:
            self.src.set_markup(f'<span foreground="{RED}">Empty: type what you said, or press Drop clip.</span>')
            return
        self.refs[self.current] = ("ok", text)
        self._save_refs()
        self._goto_next()

    def _drop(self) -> None:
        if self.current:
            self.refs[self.current] = ("skip", self._row()["typed"])
            self._save_refs()
            self._goto_next()

    def _unmark(self) -> None:
        if self.current and self.refs.pop(self.current, None):
            self._save_refs()
            self._show_detail(self.current)

    def _goto_next(self) -> None:
        names = [r["name"] for r in self.rows]
        i = names.index(self.current) if self.current in names else -1
        nxt = next((n for n in names[i + 1:] + names[:i + 1] if n not in self.refs and n != self.current), None)
        if nxt:
            self._select(nxt)
        else:
            self.clip_list.unselect_all()
            self._show_detail(None)

    # playback
    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_play()
            return
        if not (self.play_enabled and self.current):
            return
        if self._sd is None:
            try:
                import sounddevice
                self._sd = sounddevice
            except Exception as e:  # noqa: BLE001
                self.src.set_markup(f'<span foreground="{RED}">can\'t play audio: {esc(str(e))}</span>')
                self.play_enabled = False
                return
        audio = tuning.load_wav(self.clips / self.current)
        self._sd.stop()
        self._sd.play(audio, 16000)
        self._playing = True
        self.play_btn.set_label("■ Sto_p")
        self._play_timer = GLib.timeout_add(int(len(audio) / 16) + 200, self._play_ended)

    def _play_ended(self) -> bool:
        self._play_timer = 0
        self._stop_play()
        return False

    def _stop_play(self) -> None:
        if self._play_timer:
            GLib.source_remove(self._play_timer)
            self._play_timer = 0
        if self._playing and self._sd is not None:
            self._sd.stop()
        self._playing = False
        self.play_btn.set_label("▶ _Play")

    # ------------------------------------------------------------------ tab 3: compare
    def _compare_page(self) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.pack_start(Gtk.Label(label="Models to compare. They run on the CPU at low priority, so you can keep "
                                       "dictating meanwhile.", xalign=0, wrap=True), False, False, 0)
        self.flow = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, max_children_per_line=3, homogeneous=True)
        self.model_checks = {}
        box.pack_start(self.flow, False, False, 0)
        dl = Gtk.Box(spacing=10)
        self.dl_btn = Gtk.Button(label="Download models…")
        self.dl_btn.set_tooltip_text("only downloaded models are listed; nothing is downloaded without asking")
        self.dl_btn.connect("clicked", lambda *_: self._open_downloader())
        self.no_models = Gtk.Label(xalign=0, wrap=True)
        dl.pack_start(self.dl_btn, False, False, 0)
        dl.pack_start(self.no_models, True, True, 0)
        box.pack_start(dl, False, False, 0)
        self.downloader = None

        lang = Gtk.Box(spacing=12)
        lang.pack_start(Gtk.Label(label="Language of each clip:"), False, False, 0)
        self.lang_radios = {}
        group = None
        for key, text in (("base", "detected by base, like real use"), ("tiny", "detected by tiny (faster)"),
                          ("ref", "the true one, from your corrections (best case)")):
            rb = Gtk.RadioButton.new_with_label_from_widget(group, text)
            group = group or rb
            self.lang_radios[key] = rb
            lang.pack_start(rb, False, False, 0)
        box.pack_start(lang, False, False, 0)
        self._fill_models()

        run = Gtk.Box(spacing=10)
        self.run_btn = Gtk.Button.new_with_mnemonic("▶ _Run comparison")
        self.run_btn.get_style_context().add_class("suggested-action")
        self.run_btn.connect("clicked", lambda *_: self._run_or_stop())
        self.cmp_state = Gtk.Label(xalign=0, wrap=True)
        run.pack_start(self.run_btn, False, False, 0)
        run.pack_start(self.cmp_state, True, True, 0)
        box.pack_start(run, False, False, 4)
        self.cmp_bar = Gtk.ProgressBar(show_text=True)
        self.cmp_bar.set_text("not running")
        box.pack_start(self.cmp_bar, False, False, 0)

        self.res_head = Gtk.Label(xalign=0, wrap=True)
        box.pack_start(self.res_head, False, False, 6)
        self.res_store = Gtk.ListStore(str, str, str, str, str, str, str, int)
        tv = Gtk.TreeView(model=self.res_store)
        for i, title in enumerate(("Model", "Words wrong", "Letters wrong", "Words wrong, uk", "Words wrong, en",
                                   "Seconds a clip", "Slowest")):
            cell = Gtk.CellRendererText(xalign=0 if i == 0 else 1)
            col = Gtk.TreeViewColumn(title, cell, text=i, weight=7)
            col.set_expand(i == 0)
            tv.append_column(col)
        box.pack_start(tv, False, False, 0)
        self.lid_label = Gtk.Label(xalign=0, wrap=True)
        box.pack_start(self.lid_label, False, False, 0)

        self.details = Gtk.Expander(label="Details: every clip, every model")
        self.out_view = Gtk.TextView(editable=False, monospace=True, wrap_mode=Gtk.WrapMode.NONE)
        osw = Gtk.ScrolledWindow()
        osw.add(self.out_view)
        self.details.add(osw)
        self.details.connect("notify::expanded", lambda e, _p: box.child_set_property(e, "expand", e.get_expanded()))
        box.pack_start(self.details, False, False, 0)
        self._out_end = self.out_view.get_buffer().create_mark("end", self.out_view.get_buffer().get_end_iter(), False)
        return box

    def _fill_models(self):
        """List the downloaded models; detection by base/tiny only if that model is downloaded."""
        ticked = {m for m, cb in self.model_checks.items() if cb.get_active()} or DEFAULT_MODELS
        for child in self.flow.get_children():
            self.flow.remove(child)
        self.model_checks = {}
        for m in available_models():
            cb = Gtk.CheckButton(label=f"{m}   ({speed_hint(m)})")
            cb.set_active(m in ticked)
            self.model_checks[m] = cb
            self.flow.add(cb)
        self.flow.show_all()
        self.no_models.set_text("" if self.model_checks else "No speech models downloaded yet.")
        for key in ("base", "tiny"):
            ok = have_model(f"{key}-int8")
            rb = self.lang_radios[key]
            rb.set_sensitive(ok)
            rb.set_tooltip_text(None if ok else f"needs {key}-int8: Download models…")
            if rb.get_active() and not ok:
                next(r for k, r in self.lang_radios.items() if k == "ref" or have_model(f"{k}-int8")).set_active(True)

    def _open_downloader(self):
        if self.downloader is not None:
            return
        self.downloader = subprocess.Popen([sys.executable, str(ROOT / "downloader.py")])
        GLib.child_watch_add(GLib.PRIORITY_DEFAULT, self.downloader.pid, self._downloader_closed)

    def _downloader_closed(self, _pid, _status):
        self.downloader.wait()
        self.downloader = None
        self._fill_models()

    def _run_or_stop(self) -> None:
        if self.proc:
            self._stopped = True
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.cmp_state.set_text("stopping…")
            return
        models = [m for m, cb in self.model_checks.items() if cb.get_active()]
        if not models:
            self.cmp_state.set_markup(f'<span foreground="{RED}">Tick at least one model.</span>')
            return
        if not any(st == "ok" for st, _t in self.refs.values()):
            self.cmp_state.set_markup(f'<span foreground="{RED}">Correct a few clips first (2 · Review): '
                                      'the scores compare against your corrections.</span>')
            return
        lang_from = next(k for k, rb in self.lang_radios.items() if rb.get_active())
        cmd = ["nice", "-n", "19", sys.executable, "-u", str(ROOT / "tools" / "compare_models.py"), str(self.clips),
               "--models", ",".join(models), "--lang-from", lang_from, "--progress",
               "--json", str(self.clips / RESULTS)]
        self.out_view.get_buffer().set_text("")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     start_new_session=True, cwd=str(ROOT))
        self._stopped = False
        self._t0 = time.time()
        self._prog = (0, 1, "starting…")
        self.run_btn.set_label("■ _Stop")
        self.run_btn.get_style_context().remove_class("suggested-action")
        self.cmp_state.set_text(f"running {len(models)} models on your corrected clips")
        self._update_bar()
        self._update_tabs()
        threading.Thread(target=self._read_proc, args=(self.proc,), daemon=True).start()
        GLib.timeout_add(1000, self._tick)

    def _read_proc(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            GLib.idle_add(self._on_line, line.rstrip("\n"))
        rc = proc.wait()
        GLib.idle_add(self._on_done, rc)

    def _on_line(self, line: str) -> bool:
        if line.startswith("@progress "):
            _tag, done, total, label = line.split(" ", 3)
            self._prog = (int(done), int(total), label)
            self._update_bar()
        else:
            buf = self.out_view.get_buffer()
            buf.insert(buf.get_end_iter(), line + "\n")
            self.out_view.scroll_mark_onscreen(self._out_end)
        return False

    def _update_bar(self) -> None:
        done, total, label = self._prog
        elapsed = time.time() - self._t0
        left = f" · about {hms(elapsed / done * (total - done))} left" if done else ""
        self.cmp_bar.set_fraction(done / total if total else 0)
        self.cmp_bar.set_text(f"{label} · {hms(elapsed)}{left}")

    def _tick(self) -> bool:
        if self.proc:
            self._update_bar()
            return True
        return False

    def _on_done(self, rc: int) -> bool:
        self.proc = None
        self.run_btn.set_label("▶ _Run comparison")
        self.run_btn.get_style_context().add_class("suggested-action")
        took = hms(time.time() - self._t0)
        if self._stopped:
            self.cmp_state.set_text("Stopped.")
            self.cmp_bar.set_text("stopped")
        elif rc == 0:
            self._load_results()
            self.cmp_state.set_markup(f"<b>Done</b> in {took}.")
            self.cmp_bar.set_fraction(1)
            self.cmp_bar.set_text(f"done in {took}")
        else:
            self.cmp_state.set_markup(f'<span foreground="{RED}">Failed (exit code {rc}): see Details.</span>')
            self.cmp_bar.set_text("failed")
            self.details.set_expanded(True)
        self._update_tabs()
        return False

    def _load_results(self) -> None:
        try:
            data = json.loads((self.clips / RESULTS).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.res_head.set_text("No results yet: review some clips, tick the models, press Run.")
            return
        self.results = data
        self.res_store.clear()
        scored = [s for s in data["systems"] if s["name"] != "(typed live)" and s.get("wer") is not None]
        best = min(scored, key=lambda s: s["wer"])["name"] if scored else None
        for s in sorted(data["systems"], key=lambda s: (s.get("wer") is None, s.get("wer") or 0)):
            star = "★ " if s["name"] == best else ""
            self.res_store.append([star + s["name"], pct(s.get("wer")), pct(s.get("cer")), pct(s.get("wer_uk")),
                                   pct(s.get("wer_en")), secs(s.get("avg")), secs(s.get("max")),
                                   int(Pango.Weight.BOLD if star else Pango.Weight.NORMAL)])
        lang = {"base": "detected by base", "tiny": "detected by tiny", "ref": "the true one"}[data["lang_from"]]
        self.res_head.set_markup(
            f"<b>Results from {esc(data['time'])}</b> · {data['clips']} corrected clips "
            f"({data.get('uk', 0)} uk, {data.get('en', 0)} en) · language: {lang}. "
            "<b>Lower is better</b>; ★ = fewest wrong words. \"(typed live)\" is what the app typed at the time.")
        lid = data.get("lid", {})
        self.lid_label.set_text("Language detection right: " + " · ".join(
            f"{who} {r}/{n}" for who, (r, n) in lid.items()) if lid else "")

    # ------------------------------------------------------------------ shared
    def refresh(self, force: bool = False) -> None:
        sig = (mtime(self.clips / "index.tsv"), mtime(self.clips / "refs.tsv"), mtime(CONFIG), app_pid())
        if sig == self._sig and not force:
            return
        self._sig = sig
        self.rows = tuning.read_index(self.clips)
        self.refs = tuning.read_refs(self.clips)
        for r in self.rows:
            r["match"], r["match_score"] = tuning.best_script_match(r["typed"], self.script)
        self._update_record()
        self._update_review()
        self._update_tabs()

    def _update_tabs(self) -> None:
        n = len(self.rows)
        reviewed = sum(r["name"] in self.refs for r in self.rows)
        self.tabs[0].set_text(f"1 · Record ({n})")
        self.tabs[1].set_text(f"2 · Review ({reviewed}/{n})" + (" ✔" if n and reviewed == n else ""))
        self.tabs[2].set_text("3 · Compare" + (" (running…)" if self.proc else " ✔" if self.results else ""))

    def _on_destroy(self, *_) -> None:
        self._stop_play()
        if self.proc:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        Gtk.main_quit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="?", default=str(tuning.CLIPS))
    ap.add_argument("--no-play", action="store_true", help="don't play audio (for testing)")
    args = ap.parse_args()
    if legacy_running():  # the old version still writes its clips under its old name
        d = Gtk.MessageDialog(message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.OK,
                              text="Stenographist — Tuning")
        d.set_position(Gtk.WindowPosition.CENTER)
        d.format_secondary_text("The old Whisper Live is still running.\nQuit it from its tray menu and start "
                                "Stenographist once (your recordings move over), then open this window again.")
        d.run()
        return
    migrate()
    win = TuningWindow(Path(args.clips), play=not args.no_play)
    win.show_all()
    win.apply_detail_visibility()  # show_all() showed everything; hide what the current state hides
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: (win.destroy(), False)[1])
    Gtk.main()


if __name__ == "__main__":
    main()
