"""Recordings that keep the two sides of a call apart.

The OpenHiNotes desktop app records what the microphone hears and what the
computer plays as two channels of one file. That says something no
diarization can: a voice on the second channel is at the other end of the
call, a voice on the first one is in the room. Each channel is diarized on
its own, so a person here and a person there are never taken for one another,
and two people talking at once are on two channels.

What the channels do not say is *who* is in the room. It can be one person or
several around one microphone, so the microphone channel is diarized like any
recording; the consumer is told which speakers are local and may conclude
something when there is only one.

With loudspeakers the microphone also hears the other end. Those voices come
out of the microphone channel as speakers of their own. They are recognised by
two things together: they talk only while the other channel does, and their
sound rises and falls with it. The first alone would also drop someone who
only says "yes" and "mm" while the others talk.

Pure numpy, unit-testable without torch.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

MIC = "mic"
OTHERS = "others"

# A speaker of the microphone channel who talks at least this much of the time
# over the other channel is its echo. In a conversation people overlap for a
# tenth of the time or so; an echo overlaps for nearly all of it.
ECHO_OVERLAP = 0.7
# The sound of the loudspeakers reaches the microphone late, and the recorder
# lines the two sources up to within a fraction of a second.
ECHO_SLACK = 0.3
# How alike the loudness of the two channels must be over those turns (1 =
# identical, 0 = unrelated). On read clips of 5 to 18 s, simulated echoes (20 to
# 250 ms late, reverberation up to 0.7 s, noise) gave 0.82 or more and
# unrelated speech 0.42 or less. Over 1.2 s unrelated speech reaches 0.77, so a
# voice heard less than ECHO_MIN_SPEECH in all is never called an echo.
ECHO_LIKENESS = 0.65
ECHO_MIN_SPEECH = 3.0
_FRAME = 0.02


def _union(turns: List[Dict], slack: float = 0.0) -> List[Tuple[float, float]]:
    out: List[List[float]] = []
    for start, end in sorted((float(t["start"]) - slack, float(t["end"]) + slack) for t in turns):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def _covered(turns: List[Dict], spans: List[Tuple[float, float]]) -> float:
    return sum(
        max(0.0, min(end, b) - max(start, a))
        for start, end in _union(turns) for a, b in spans
    )


def _loudness(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    size = int(_FRAME * sample_rate)
    frames = np.asarray(audio[: len(audio) // size * size], dtype=np.float32).reshape(-1, size)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def likeness(mic: np.ndarray, others: np.ndarray, turns: List[Dict], sample_rate: int = 16000) -> float:
    """Correlation of the loudness of the two channels during *turns*, at the
    best delay within ``ECHO_SLACK`` either way."""
    a, b = _loudness(mic, sample_rate), _loudness(others, sample_rate)
    n = min(len(a), len(b))
    inside = np.zeros(n, dtype=bool)
    for start, end in _union(turns):
        inside[int(start / _FRAME): int(end / _FRAME)] = True
    where = np.flatnonzero(inside)
    best = 0.0
    reach = int(round(ECHO_SLACK / _FRAME))
    for lag in range(-reach, reach + 1):
        k = where[(where + lag >= 0) & (where + lag < n)]
        if len(k) < 10:
            continue
        x, y = a[k], b[k + lag]
        spread = float(x.std() * y.std())
        if spread > 0:
            best = max(best, float(np.mean((x - x.mean()) * (y - y.mean()))) / spread)
    return best


def echo_speakers(
    mic: List[Dict], others: List[Dict], alike: Callable[[List[Dict]], float], overlap: float = ECHO_OVERLAP,
) -> List[str]:
    """Labels of the microphone channel that are the other channel, heard
    through the loudspeakers. ``alike(turns)`` is :func:`likeness` on the
    audio of the recording."""
    spans = _union(others, ECHO_SLACK)
    by_speaker: Dict[str, List[Dict]] = {}
    for turn in mic:
        by_speaker.setdefault(turn["speaker"], []).append(turn)
    echoes = []
    for speaker, turns in by_speaker.items():
        total = sum(b - a for a, b in _union(turns))
        if total >= ECHO_MIN_SPEECH and _covered(turns, spans) / total >= overlap and alike(turns) >= ECHO_LIKENESS:
            echoes.append(speaker)
    return sorted(echoes)


def combine(mic: List[Dict], others: List[Dict], echoes: List[str] = ()) -> Dict:
    """One diarization from those of the two channels, without the *echoes*
    of :func:`echo_speakers`.

    Speakers are renamed in order of appearance (``SPEAKER_00``, ...). Returns
    ``{"turns", "tracks": {label: "mic" | "others"}, "echoes": number of
    microphone speakers dropped}``.
    """
    tagged = [(MIC, t) for t in mic if t["speaker"] not in echoes] + [(OTHERS, t) for t in others]
    tagged.sort(key=lambda item: (item[1]["start"], item[1]["end"]))
    names: Dict[Tuple[str, str], str] = {}
    turns, tracks = [], {}
    for track, turn in tagged:
        name = names.setdefault((track, turn["speaker"]), f"SPEAKER_{len(names):02d}")
        tracks[name] = track
        turns.append({**turn, "speaker": name})
    return {"turns": turns, "tracks": tracks, "echoes": len(echoes)}


def remote_count(num_speakers: Optional[int], local: int) -> Optional[int]:
    """How many people are at the other end, out of *num_speakers* in all.

    The person recording counts even when they said nothing.
    """
    if not num_speakers:
        return None
    return max(1, int(num_speakers) - max(1, local))
