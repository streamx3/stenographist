#!/usr/bin/env python3
"""Turn saved clips into a test set: listen to each one, fix what the app typed, press Enter.

The edit line starts pre-filled with the best guess: your earlier correction, else the reading-script
sentence the clip matches (tools/reading_script.txt), else what was typed live. Fix it and press Enter.
Corrections go to refs.tsv next to the clips and are saved after every clip, so you can stop any time.

  .venv/bin/python tools/review_clips.py [clips_dir] [--all] [--no-play]

Commands (typed at the end of the line, no need to clear it):
  /p play again   /s skip for now   /x drop this clip (noise, cut off)   /q quit
Pause dictation (Alt+F6) while reviewing, or the playback gets dictated into this terminal.
"""
import argparse
import sys
from pathlib import Path

import tuning

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("clips", nargs="?", default=str(tuning.CLIPS))
ap.add_argument("--all", action="store_true", help="also go over clips you already reviewed")
ap.add_argument("--no-play", action="store_true", help="don't play the audio")
args = ap.parse_args()

clips = Path(args.clips)
rows = tuning.read_index(clips)
refs = tuning.read_refs(clips)
script = tuning.script_lines()
todo = [r for r in rows if args.all or r["name"] not in refs]
if not rows:
    sys.exit(f"no clips in {clips}: tick 'Save recordings for tuning' in the tray menu and dictate a few phrases")
if not todo:
    sys.exit(f"all {len(rows)} clips are reviewed; run tools/compare_models.py (or use --all to go over them again)")

interactive = sys.stdin.isatty()
if interactive:
    import readline  # noqa: F401  (gives input() line editing + the pre-filled text)

sd = None
if not args.no_play:
    try:
        import sounddevice as sd
    except Exception as e:  # no audio: review without playback
        print(f"(no playback: {e})")
    else:
        print("Playing each clip. Pause dictation (Alt+F6) first, or the playback gets typed in here.")


def play(row):
    if sd is not None:
        sd.stop()
        sd.play(tuning.load_wav(clips / row["name"]), 16000)


def ask(prefill: str) -> str:
    if not interactive:
        return input().strip()
    readline.set_startup_hook(lambda: readline.insert_text(prefill))
    try:
        return input("fix> ").strip()
    finally:
        readline.set_startup_hook(None)


print("Enter = keep the line as shown · /p play again · /s skip · /x drop clip · /q quit\n")
done = dropped = 0
for i, row in enumerate(todo, 1):
    status, old = refs.get(row["name"], ("", ""))
    guess, src = old, "your earlier correction"
    if not guess:
        match, score = tuning.best_script_match(row["typed"], script)
        guess, src = (match, f"reading script, {score:.0%} match") if score >= 0.6 else (row["typed"], "typed live")
    print(f"[{i}/{len(todo)}] {row['name']}  {row['secs']:.1f}s  {row['lang']}  ({row['model']})")
    print(f"  typed: {row['typed']}")
    print(f"  line below: {src}" + ("  [was dropped]" if status == "skip" else ""))
    play(row)
    while True:
        try:
            ans = ask(guess)
        except EOFError:
            ans = "/q"
        # a command counts at the end of the line too, so there's no need to clear the pre-filled text first
        cmd = next((c for c in ("/p", "/s", "/x", "/q") if ans.endswith(c)), None)
        if cmd == "/p":
            play(row)
            continue
        break
    if cmd == "/q":
        break
    if cmd == "/s":
        print()
        continue
    if cmd == "/x":
        refs[row["name"]] = ("skip", row["typed"])
        dropped += 1
    else:
        refs[row["name"]] = ("ok", ans or guess)  # empty = keep the suggestion (when piped)
        done += 1
    tuning.write_refs(clips, refs)
    print()

if sd is not None:
    sd.stop()
left = sum(r["name"] not in refs for r in rows)
print(f"saved {done} corrections, dropped {dropped} clips, {left} still to review -> {clips / 'refs.tsv'}")
if done:
    print("next: .venv/bin/python tools/compare_models.py")
