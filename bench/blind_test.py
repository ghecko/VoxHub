#!/usr/bin/env python3
"""
Blind listening test between two saved runs.

    python bench/blind_test.py --data bench/data bench/results/voxtral_new bench/results/cohere_native

A reference corrected from a model's draft favours that model. This asks the
only judge that does not: it cuts the passages where the two transcripts
disagree out of the recordings and writes one HTML page that plays each and
shows both versions, in random order and without saying which run is which.
Hesitations and immediate repetitions are out of both, as in ``wer_nd``, and so
are case and punctuation: they would give the model away.

The page holds the audio of the recordings: it is a local file, keep it where
the recordings are. Needs ffmpeg.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import _HESITATIONS, normalize_text  # noqa: E402

CONTEXT = 5        # words both agree on, shown on each side of a disagreement
MARGIN = 0.6       # seconds of audio around the words shown
LONGEST = 16.0     # longer passages tell too many stories at once
AUDIO = (".wav", ".mp3", ".hda", ".m4a", ".flac", ".ogg", ".opus")


def tokens(words):
    """``[(word, start, end)]`` without hesitations and immediate repetitions."""
    out = []
    for w in sorted(words, key=lambda w: w["start"]):
        for t in normalize_text(w["word"]):
            if t in _HESITATIONS:
                continue
            out.append((t, w["start"], w["end"]))
            for size in (3, 2, 1):
                tail = [x[0] for x in out[-2 * size:]]
                if len(tail) == 2 * size and tail[:size] == tail[size:]:
                    del out[-size:]
                    break
    return out


def disagreements(a, b):
    """``[(a0, a1, b0, b1)]``: the word ranges where the two differ; ranges
    separated by fewer than three common words are one passage."""
    from difflib import SequenceMatcher

    blocks = SequenceMatcher(None, [t[0] for t in a], [t[0] for t in b], autojunk=False).get_opcodes()
    found = []
    for tag, a0, a1, b0, b1 in blocks:
        if tag == "equal":
            continue
        if found and a0 - found[-1][1] < 3:
            found[-1] = (found[-1][0], a1, found[-1][2], b1)
        else:
            found.append((a0, a1, b0, b1))
    return found


def passages(stem, a, b):
    out = []
    for a0, a1, b0, b1 in disagreements(a, b):
        # The context is the same words on both sides: as many before, as many after
        before, after = min(CONTEXT, a0, b0), min(CONTEXT, len(a) - a1, len(b) - b1)
        shown_a, shown_b = a[a0 - before: a1 + after], b[b0 - before: b1 + after]
        if not shown_a or not shown_b:
            continue
        start = min(shown_a[0][1], shown_b[0][1]) - MARGIN
        end = max(shown_a[-1][2], shown_b[-1][2]) + MARGIN
        if end - start > LONGEST:
            continue
        # One small word more or less ("ne", "et") is a matter of style
        weight = sum(len(t[0]) for t in a[a0:a1] + b[b0:b1])
        if weight < 5:
            continue

        def split(shown, lo, hi, first):
            words = [t[0] for t in shown]
            lo, hi = lo - first, hi - first
            return [" ".join(words[:lo]), " ".join(words[lo:hi]), " ".join(words[hi:])]

        out.append({
            "stem": stem, "start": max(0.0, start), "end": end,
            "texts": [split(shown_a, a0, a1, a0 - before), split(shown_b, b0, b1, b0 - before)],
        })
    return out


def clip(path, start, end):
    run = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", path,
         "-af", "loudnorm=I=-18:TP=-2", "-ac", "1", "-ar", "24000", "-b:a", "48k", "-f", "mp3", "-"],
        capture_output=True)
    if run.returncode or not run.stdout:
        raise RuntimeError(f"ffmpeg could not cut {path}: {run.stderr.decode(errors='replace')[:200]}")
    return base64.b64encode(run.stdout).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs=2, help="Two folders written by run_bench.py --out")
    ap.add_argument("--data", required=True, help="Folder with the recordings")
    ap.add_argument("--count", type=int, default=30, help="Passages to judge (default 30)")
    ap.add_argument("--only", action="append", help="Only recordings whose name starts with this (repeatable)")
    ap.add_argument("--seed", type=int, default=None, help="Same draw every time")
    ap.add_argument("--out", default="blind_test.html")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    names = [os.path.basename(os.path.normpath(r)) for r in args.runs]
    by_file = {}
    for audio in sorted(glob.glob(os.path.join(args.data, "*"))):
        stem, ext = os.path.splitext(os.path.basename(audio))
        if ext.lower() not in AUDIO or (args.only and not stem.startswith(tuple(args.only))):
            continue
        hyps = [sorted(glob.glob(os.path.join(glob.escape(r), glob.escape(stem) + ".*.json"))) for r in args.runs]
        if not all(hyps):
            continue
        sides = []
        for paths in hyps:
            with open(paths[0], encoding="utf-8") as f:
                sides.append(tokens(json.load(f).get("words") or []))
        found = passages(stem, *sides)
        rng.shuffle(found)
        if found:
            by_file[audio] = found
        print(f"{stem[:40]}: {len(found)} passages where they disagree")
    if not by_file:
        print("No recording has a hypothesis with words in both folders")
        return 1

    # From every recording in turn, so that the longest one does not decide alone
    drawn = []
    while len(drawn) < args.count and any(by_file.values()):
        for audio, found in by_file.items():
            if found and len(drawn) < args.count:
                drawn.append((audio, found.pop()))
    rng.shuffle(drawn)
    items = []
    for audio, p in drawn:
        order = [0, 1]
        rng.shuffle(order)
        items.append({
            "audio": clip(audio, p["start"], p["end"]), "file": p["stem"][:12], "at": round(p["start"], 1),
            "texts": [p["texts"][k] for k in order], "order": order,
        })
    payload = json.dumps({"names": names, "items": items}, ensure_ascii=False).replace("<", "\\u003c")
    with open(os.path.join(HERE, "blind_test.template.html"), encoding="utf-8") as f:
        page = f.read().replace("/*DATA*/null", payload)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{len(items)} passages written to {args.out}. It contains audio of the recordings: keep it local.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
