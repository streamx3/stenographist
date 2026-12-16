"""Shared bits for the tuning tools: the saved clips, the corrected references, and error rates.

Files in the clips folder (default ~/.local/share/stenographist/clips):
  index.tsv  written by the app:          name  lang  model  secs  typed-text
  refs.tsv   written by review_clips.py:  name  ok|skip  reference-text
"""
import difflib
import re
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import CLIPS  # noqa: E402,F401  (re-exported for the tools)
SCRIPT = Path(__file__).resolve().parent / "reading_script.txt"


def read_index(clips: Path) -> list[dict]:
    rows = []
    path = clips / "index.tsv"
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, lang, model, secs, text = (line.split("\t") + [""] * 5)[:5]
        rows.append({"name": name, "lang": lang, "model": model, "decode_s": float(secs or 0), "typed": text,
                     "secs": clip_seconds(clips / name)})
    return rows


def clip_seconds(path: Path) -> float:
    """Length of a saved clip (16 kHz mono 16-bit WAV) from its file size, without reading it."""
    try:
        return max(path.stat().st_size - 44, 0) / 32000
    except OSError:
        return 0.0


def read_refs(clips: Path) -> dict[str, tuple[str, str]]:
    """name -> (status, reference). status: ok = use it, skip = bad clip, leave it out."""
    refs = {}
    path = clips / "refs.tsv"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, status, text = (line.split("\t") + [""] * 3)[:3]
            if name:
                refs[name] = (status, text)
    return refs


def write_refs(clips: Path, refs: dict[str, tuple[str, str]]) -> None:
    tmp = clips / "refs.tsv.tmp"
    tmp.write_text("".join(f"{n}\t{s}\t{t}\n" for n, (s, t) in refs.items()), encoding="utf-8")
    tmp.replace(clips / "refs.tsv")


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def script_lines() -> list[str]:
    return [s.strip() for s in SCRIPT.read_text(encoding="utf-8").splitlines() if s.strip()] if SCRIPT.exists() else []


# --------------------------------------------------------------------------- scoring

_APOS = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "‘": "'"})


def words(text: str) -> list[str]:
    """Lowercase words without punctuation; apostrophes and hyphens inside a word are kept (п'ять, будь-що)."""
    return re.findall(r"\w+(?:['-]\w+)*", text.translate(_APOS).lower())


def edits(a: list, b: list) -> int:
    """Levenshtein distance between two sequences (substitutions + insertions + deletions)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def errors(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """(word errors, reference words, char errors, reference chars), punctuation and case ignored."""
    rw, hw = words(ref), words(hyp)
    rc, hc = " ".join(rw), " ".join(hw)
    return edits(rw, hw), len(rw), edits(rc, hc), len(rc)


def ref_language(text: str) -> str:
    """uk if the reference is mostly Cyrillic, else en (good enough for a uk/en speaker)."""
    letters = [c for c in text if c.isalpha()]
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters)
    return "uk" if letters and cyr / len(letters) >= 0.5 else "en"


def best_script_match(hyp: str, lines: list[str]) -> tuple[str, float]:
    """The reading-script sentence closest to what was typed, and how close (0..1)."""
    h = " ".join(words(hyp))
    best, score = "", 0.0
    for s in lines:
        r = difflib.SequenceMatcher(None, h, " ".join(words(s))).ratio()
        if r > score:
            best, score = s, r
    return best, score
