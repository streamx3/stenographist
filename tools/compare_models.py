#!/usr/bin/env python3
"""Compare Whisper models on your recorded clips and score them against your corrections.

Clips come from "Save recordings for tuning" (~/.local/share/stenographist/clips); corrections from the tuning
window or tools/review_clips.py (refs.tsv). For each clip: language detection by tiny/base (restricted to
--langs), then each model's transcription with the language forced (as detected by --lang-from).

With corrections it prints word and character error rates per model (lower is better), split by
language, plus how often tiny/base picked the right language. Without, it only shows outputs side by side.

  .venv/bin/python tools/compare_models.py [clips_dir] [--models a,b,...] [--lang-from base|tiny|ref]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import openvino_genai as g  # noqa: E402

import dictate  # noqa: E402
import tuning  # noqa: E402
from paths import have_model  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("clips", nargs="?", default=str(tuning.CLIPS))
ap.add_argument("--models", default="small-int8,small-uk-cv17-int8,small-uk-kse-int8,small-uk-vumenira-int8,"
                                    "large-v3-turbo-int8")
ap.add_argument("--langs", default="en,uk")
ap.add_argument("--device", default="CPU")
ap.add_argument("--lang-from", choices=("base", "tiny", "ref"), default="base",
                help="which language to force: detected by base/tiny (realistic), or the reference's (best case)")
ap.add_argument("--all-clips", action="store_true", help="also run clips you haven't reviewed (not scored)")
ap.add_argument("--progress", action="store_true", help="print '@progress done total label' lines (for the GUI)")
ap.add_argument("--json", help="also write the summary to this file")
args = ap.parse_args()

clips = Path(args.clips)
refs = tuning.read_refs(clips)
rows = [r for r in tuning.read_index(clips) if refs.get(r["name"], ("ok",))[0] != "skip"]
reviewed = [r for r in rows if r["name"] in refs]
unreviewed = len(rows) - len(reviewed)
if reviewed and not args.all_clips:
    rows = reviewed
if not rows:
    sys.exit(f"no clips in {clips}: tick 'Save recordings for tuning' in the tray menu and dictate a few phrases")
for r in rows:
    r["ref"] = refs[r["name"]][1] if r["name"] in refs else None
    r["ref_lang"] = tuning.ref_language(r["ref"]) if r["ref"] else None
    r["audio"] = tuning.load_wav(clips / r["name"])
scored = [r for r in rows if r["ref"] is not None]
print(f"{len(rows)} clips from {clips}, {len(scored)} with corrections"
      + (f" ({unreviewed} not reviewed yet)" if unreviewed else "") + "\n", flush=True)

# nothing is downloaded from here: models that aren't downloaded are skipped (stenographist --models gets them)
models = [m for m in args.models.split(",") if have_model(m)]
for m in args.models.split(","):
    if not have_model(m):
        print(f"skipping {m}: not downloaded", flush=True)
if not models:
    sys.exit("none of the models to compare is downloaded: get some with `stenographist --models`")
lids = [m for m in ("tiny-int8", "base-int8") if have_model(m)]
if args.lang_from != "ref" and f"{args.lang_from}-int8" not in lids:
    sys.exit(f"detecting the language with {args.lang_from} needs {args.lang_from}-int8, which isn't downloaded: "
             "get it with `stenographist --models`, or use --lang-from ref")
total, done = (len(lids) + len(models)) * len(rows), 0


def progress(label: str, step: int = 1) -> None:
    global done
    done += step
    if args.progress:
        print(f"@progress {done} {total} {label}", flush=True)


langs = args.langs.split(",")
for lid_name in lids:
    progress(f"loading {lid_name} (language detection)", 0)
    p = g.WhisperPipeline(str(dictate.resolve_model(lid_name)), "CPU", CACHE_DIR=str(dictate.CACHE_DIR))
    cfg = p.get_generation_config()
    full = dict(cfg.lang_to_id)
    cfg.lang_to_id = {f"<|{c}|>": full[f"<|{c}|>"] for c in langs}
    cfg.max_new_tokens, cfg.return_timestamps = 1, False
    for i, r in enumerate(rows, 1):
        r["lid " + lid_name] = p.generate(r["audio"], cfg).language.strip("<|>")  # own key: lid models can be compared too
        progress(f"language detection ({lid_name}): clip {i} of {len(rows)}")
    del p


def forced_language(r) -> str:
    if args.lang_from == "ref" and r["ref_lang"]:
        return r["ref_lang"]
    return r[f"lid {args.lang_from}-int8"]


timing = {}
for m in models:
    progress(f"loading {m}", 0)
    t = dictate.Transcriber(m, args.device, langs, "transcribe", None, 1)
    timing[m] = []
    for i, r in enumerate(rows, 1):
        t.set_languages([forced_language(r)])
        t0 = time.time()
        r[m] = t(r["audio"])
        timing[m].append(time.time() - t0)
        progress(f"{m}: clip {i} of {len(rows)}")
    del t
print()

systems = ["typed"] + list(timing)  # "typed" = what the app typed live (with whatever model was active then)
label = {"typed": "(typed live)"}


def clip_rate(r, s):
    if r["ref"] is None:
        return "     "
    we, rw, _, _ = tuning.errors(r["ref"], r[s])
    return f"{we / max(rw, 1):4.0%} "


for r in rows:
    lid = " ".join(f"{m.split('-')[0]}={r['lid ' + m]}" for m in lids)
    head = f"── {r['name']}  ({len(r['audio']) / 16000:.1f}s)  LID {lid} live={r['lang']}"
    print(head + (f"  actual={r['ref_lang']}" if r["ref_lang"] else ""))
    if r["ref"] is not None:
        print(f"   {'reference':24s}      {r['ref']}")
    for s in systems:
        print(f"   {label.get(s, s):24s} {clip_rate(r, s)}{r[s]}")
print()


def rate(subset, s, char=False) -> float | None:
    e = n = 0
    for r in subset:
        we, rw, ce, rc = tuning.errors(r["ref"], r[s])
        e, n = e + (ce if char else we), n + (rc if char else rw)
    return e / n if n else None


def pct(x: float | None) -> str:
    return f"{x:6.1%}" if x is not None else "     -"


summary = {"time": time.strftime("%Y-%m-%d %H:%M"), "clips": len(scored), "lang_from": args.lang_from,
           "systems": [], "lid": {}}
if scored:
    by_lang = {lang: [r for r in scored if r["ref_lang"] == lang] for lang in ("uk", "en")}
    summary.update(uk=len(by_lang["uk"]), en=len(by_lang["en"]))
    print(f"Error rates on {len(scored)} corrected clips (lower is better; punctuation and case ignored)")
    print(f"{'':24s}    WER    CER  WER uk  WER en   avg s   max s")
    for s in systems:
        t = timing.get(s)
        row = {"name": label.get(s, s), "wer": rate(scored, s), "cer": rate(scored, s, True),
               "wer_uk": rate(by_lang["uk"], s), "wer_en": rate(by_lang["en"], s),
               "avg": float(np.mean(t)) if t else None, "max": float(np.max(t)) if t else None}
        summary["systems"].append(row)
        speed = f"  {row['avg']:6.2f}  {row['max']:6.2f}" if t else "       (model varied)"
        print(f"{row['name']:24s} {pct(row['wer'])} {pct(row['cer'])} {pct(row['wer_uk'])}  {pct(row['wer_en'])}{speed}")
    print(f"clips: {len(by_lang['uk'])} uk, {len(by_lang['en'])} en · languages forced from: {args.lang_from}")
    for who, key in [(m.split("-")[0], "lid " + m) for m in lids] + [("live", "lang")]:
        right = sum(r[key] == r["ref_lang"] for r in scored)
        summary["lid"][who] = [right, len(scored)]
        print(f"language detection {who:5s} right on {right}/{len(scored)} clips")
else:
    for m, ts in timing.items():
        summary["systems"].append({"name": m, "avg": float(np.mean(ts)), "max": float(np.max(ts))})
        print(f"{m:24s} avg {np.mean(ts):.2f}s  max {np.max(ts):.2f}s")
    if len(lids) == 2:
        agree = sum(r["lid tiny-int8"] == r["lid base-int8"] for r in rows)
        print(f"LID tiny vs base agree on {agree}/{len(rows)} clips · correct clips first to get scores")
if args.json:
    Path(args.json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
