"""Find a transcript that ends in a repetition loop.

An autoregressive ASR model stuck on noise repeats itself until its token
budget runs out ("merci. merci. merci…", or a whole sentence over and over).
The loop is always the *end* of the output, often after a stretch of good
text. A share of repeated n-grams, measured over the whole output, misses
both a loop that follows good text and a loop whose period is a sentence.
This looks for the loop itself: the same block of words, repeated back to
back up to the end.

Pure Python, no dependency: unit-testable without a model.
"""

from __future__ import annotations

import re
from typing import List, Optional

_EDGES = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)

# Longest repeated block looked for, in words (a long sentence).
_MAX_PERIOD = 40
# A loop also has to cover this many words, whatever its period.
_MIN_LOOP_WORDS = 12


def _min_repeats(period: int) -> int:
    """How many times a block must come back to be a loop, not speech.

    People do say "non non non non non" or "oui, oui, oui"; nobody says the
    same eight words four times in a row.
    """
    if period == 1:
        return 12
    if period == 2:
        return 7
    if period <= 4:
        return 5
    return 4


def find_tail_loop(text: str) -> Optional[int]:
    """Index of the word where the loop's *second* round starts, or None.

    ``text.split()[:index]`` is the text with the loop said once.
    """
    raw = text.split()
    words: List[str] = [_EDGES.sub("", w).lower() for w in raw]
    n = len(words)
    best: Optional[int] = None
    for period in range(1, min(_MAX_PERIOD, n // 2) + 1):
        # The budget may cut the last round anywhere: every word only has to
        # equal the one a period before it, going back from the end.
        i = n - 1
        while i >= period and words[i] == words[i - period]:
            i -= 1
        start = i - period + 1          # first word of the first round
        covered = n - start
        if covered < _MIN_LOOP_WORDS or covered / period < _min_repeats(period):
            continue
        cut = start + period
        if best is None or cut < best:
            best = cut
    return best


def trim_tail_loop(text: str) -> str:
    """*text* with a final repetition loop said once; unchanged without one."""
    cut = find_tail_loop(text)
    return text if cut is None else " ".join(text.split()[:cut])
