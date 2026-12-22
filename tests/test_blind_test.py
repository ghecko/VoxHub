import json
import os
import shutil
import sys
import wave

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import blind_test  # noqa: E402


def _words(text):
    return [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, w in enumerate(text.split())]


COMMON = "on commence la réunion par le point sur le projet et ensuite on parle du planning".split()


def _with(change, extra=""):
    words = list(COMMON)
    words[6] = change
    return " ".join(words[:10] + ([extra] if extra else []) + words[10:])


def test_only_the_disagreement_differs_and_hesitations_do_not_count():
    a = blind_test.tokens(_words(_with("point")))
    b = blind_test.tokens(_words(_with("poing", "euh")))
    (p,) = blind_test.passages("m", a, b)
    left, right = p["texts"]
    assert (left[1], right[1]) == ("point", "poing")
    assert (left[0], left[2]) == (right[0], right[2])
    assert blind_test.passages("m", a, blind_test.tokens(_words(_with("point", "euh")))) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_page_does_not_say_which_is_which(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", [tmp_path / "one", tmp_path / "two"]
    data.mkdir()
    with wave.open(str(data / "m.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x10\x00" * 16000 * 10)
    for run, text in zip(runs, (_with("point"), _with("</script>poing"))):
        run.mkdir()
        (run / "m.wordalign.x.json").write_text(json.dumps({"words": _words(text)}), encoding="utf-8")
    out = tmp_path / "t.html"
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(data), *map(str, runs), "--seed", "1", "--out", str(out)])
    assert blind_test.main() == 0
    page = out.read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page and page.count("</script>") == 1
