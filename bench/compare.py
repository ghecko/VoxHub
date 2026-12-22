#!/usr/bin/env python3
"""
Compare saved runs side by side, without a GPU.

    python bench/compare.py --data bench/data bench/results/voxtral_new bench/results/cohere_native

For every recording and run:

* ``wer`` with its substitutions, deletions and insertions;
* ``wer_nd``, the same without disfluencies: hesitations and immediate
  repetitions are taken out of both the reference and the transcript. A
  verbatim model compared with a tidied reference loses on ``wer`` for words
  that were really said; a gap that stays on ``wer_nd`` is one of recognition;
* ``cpwer`` and ``cpwer_nd`` with the words labelled by the regular turns, and
  ``cpwer_nd_ex`` with pyannote's exclusive turns, for runs that carry them.

``--show 10`` lists the most frequent insertions, deletions and
substitutions that are left once the disfluencies are out.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from core.align import assign_word_speakers, words_to_segments  # noqa: E402
from metrics import cpwer, wer, without_disfluencies  # noqa: E402


def _relabel(words, turns):
    plain = sorted(({k: w[k] for k in ("word", "start", "end", "score") if w.get(k) is not None} for w in words),
                   key=lambda w: w["start"])
    return words_to_segments(assign_word_speakers(plain, turns))


def _tidy(segments):
    """One text per speaker, tidied as a whole: a repetition can straddle two segments."""
    texts = {}
    for s in sorted(segments, key=lambda s: s.get("start") or 0):
        texts.setdefault(s.get("speaker"), []).append(s["text"])
    return [{"start": i, "end": i + 1, "speaker": speaker, "text": without_disfluencies(" ".join(parts))}
            for i, (speaker, parts) in enumerate(texts.items())]


def _differences(ref, hyp):
    """(substituted pairs, deleted words, inserted words) of the best alignment."""
    n, m = len(ref), len(hyp)
    d = [list(range(m + 1))]
    for i in range(1, n + 1):
        row = [i]
        for j in range(1, m + 1):
            row.append(min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, row[j - 1] + 1))
        d.append(row)
    subs, dels, ins = Counter(), Counter(), Counter()
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                subs[f"{ref[i - 1]}>{hyp[j - 1]}"] += 1
            i, j = i - 1, j - 1
        elif j and d[i][j] == d[i][j - 1] + 1:
            ins[hyp[j - 1]] += 1
            j -= 1
        else:
            dels[ref[i - 1]] += 1
            i -= 1
    return subs, dels, ins


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Folders written by run_bench.py --out")
    ap.add_argument("--data", required=True, help="Folder with the <stem>.ref.json references")
    ap.add_argument("--show", type=int, default=0, metavar="N", help="List the N most frequent differences")
    args = ap.parse_args()

    rows, details = [], []
    for ref_path in sorted(glob.glob(os.path.join(args.data, "*.ref.json"))):
        stem = os.path.basename(ref_path)[: -len(".ref.json")]
        with open(ref_path, encoding="utf-8") as f:
            ref = json.load(f)
        ref_text = " ".join(s["text"] for s in ref)
        for run in args.runs:
            for path in sorted(glob.glob(os.path.join(glob.escape(run), glob.escape(stem) + ".*.json"))):
                with open(path, encoding="utf-8") as f:
                    hyp = json.load(f)
                full = wer(ref_text, hyp["text"])
                tidy_ref, tidy_hyp = without_disfluencies(ref_text), without_disfluencies(hyp["text"])
                name = os.path.basename(os.path.normpath(run))
                row = {
                    "file": stem[:14], "run": name, "wer": full["wer"],
                    "S": full["S"], "D": full["D"], "I": full["I"], "N": full["N"],
                    "wer_nd": wer(tidy_ref, tidy_hyp)["wer"],
                    "cpwer": cpwer(ref, hyp["segments"])["cpwer"],
                    "cpwer_nd": cpwer(_tidy(ref), _tidy(hyp["segments"]))["cpwer"],
                }
                if hyp.get("diarization_exclusive") and hyp.get("words"):
                    exclusive = _relabel(hyp["words"], hyp["diarization_exclusive"])
                    row["cpwer_nd_ex"] = cpwer(_tidy(ref), _tidy(exclusive))["cpwer"]
                rows.append(row)
                if args.show:
                    found = _differences(tidy_ref.split(), tidy_hyp.split())
                    details.append((stem[:14], name, found))
    if not rows:
        print("Nothing to compare: no hypothesis in these folders has a reference in --data")
        return 1

    cols = [c for c in ("file", "run", "wer", "S", "D", "I", "N", "wer_nd", "cpwer", "cpwer_nd", "cpwer_nd_ex")
            if any(c in r for r in rows)]
    table = [[f"{r[c]:.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols] for r in rows]
    widths = [max(len(c), *(len(line[i]) for line in table)) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for line in table:
        print("  ".join(v.ljust(w) for v, w in zip(line, widths)))
    for stem, name, (subs, dels, ins) in details:
        print(f"\n{stem} / {name}, disfluencies out")
        for title, counter in (("inserted", ins), ("deleted", dels), ("substituted", subs)):
            print(f"  {title} ({sum(counter.values())}): "
                  + ", ".join(f"{w} x{n}" for w, n in counter.most_common(args.show)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
