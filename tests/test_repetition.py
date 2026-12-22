import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.repetition import trim_tail_loop  # noqa: E402

SENTENCE = "je pense que c'est une bonne idée de faire ça."
GOOD = " ".join(f"mot{i}" for i in range(110))


@pytest.mark.parametrize("text, expected", [
    (" ".join([SENTENCE] * 20), SENTENCE),
    (" ".join([SENTENCE] * 20) + " je pense que", SENTENCE),   # last round cut by the token budget
    (GOOD + " merci." * 40, GOOD + " merci."),
    (GOOD + " Merci, merci." * 20, GOOD + " Merci,"),
])
def test_the_loop_is_said_once(text, expected):
    assert trim_tail_loop(text) == expected


@pytest.mark.parametrize("text", [
    "", "oui", GOOD,
    "non non non non non", "oui, oui, oui, oui, je suis d'accord",
    "un deux, un deux, un deux trois",
    "d'accord. " * 5,
    "on verra bien. on verra bien. on verra bien.",
])
def test_speech_is_left_alone(text):
    assert trim_tail_loop(text) == text
