"""Recordings whose two channels are the microphone and the other end."""
import os
import shutil
import subprocess
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
np = pytest.importorskip("numpy")

from core.tracks import combine, echo_speakers, likeness, remote_count  # noqa: E402
from test_fast_path import _Transcriber, service  # noqa: E402,F401

RATE = 16000


def _turn(start, end, speaker="A"):
    return {"start": float(start), "end": float(end), "speaker": speaker}


def _speech(seconds, seed):
    """Noise whose loudness goes up and down like syllables do."""
    rng = np.random.RandomState(seed)
    steps = np.repeat(rng.uniform(0, 1, int(seconds * 8) + 1) ** 2, RATE // 8)[: int(seconds * RATE)]
    return (rng.randn(len(steps)) * steps * 0.2).astype(np.float32)


def _late(audio, seconds, gain):
    shift = int(seconds * RATE)
    return np.concatenate([np.zeros(shift, np.float32), audio])[: len(audio)] * gain


# ── echo ──

def test_loudspeakers_heard_by_the_microphone_are_an_echo():
    others = _speech(30, 1)
    mic = _late(others, 0.15, 0.3)
    turns = [_turn(0, 30)]
    assert likeness(mic, others, turns) > 0.8
    assert echo_speakers(turns, turns, lambda t: likeness(mic, others, t)) == ["A"]


def test_someone_who_only_talks_over_the_others_is_not_an_echo():
    others, mic = _speech(30, 1), _speech(30, 2)
    over = [_turn(4, 6), _turn(12, 14), _turn(20, 22)]
    assert echo_speakers(over, [_turn(0, 30)], lambda t: likeness(mic, others, t)) == []


def test_a_voice_that_also_talks_alone_or_barely_talks_is_kept():
    alike = lambda turns: 1.0  # noqa: E731
    assert echo_speakers([_turn(0, 10), _turn(20, 30)], [_turn(0, 10)], alike) == []
    assert echo_speakers([_turn(0, 2)], [_turn(0, 10)], alike) == []


# ── the two sides together ──

def test_the_same_label_on_both_channels_is_two_people():
    out = combine([_turn(5, 9)], [_turn(0, 4), _turn(8, 12)])
    assert [t["speaker"] for t in out["turns"]] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    assert out["tracks"] == {"SPEAKER_00": "others", "SPEAKER_01": "mic"}


def test_the_speaker_count_is_shared_out():
    assert remote_count(None, 1) is None
    assert remote_count(4, 1) == 3
    assert remote_count(4, 2) == 2
    assert remote_count(3, 0) == 2      # the person recording said nothing
    assert remote_count(2, 5) == 1


# ── in the pipeline ──

class _Pyannote:
    """Answers with what was scripted for the channel it is given."""

    def __init__(self, by_level):
        self.by_level, self.asked = by_level, []

    def detect(self, audio, diarize=False, should_stop=None, extras=None, **hints):
        level = round(float(np.max(np.abs(audio))), 1)
        self.asked.append((level, hints))
        return [dict(t) for t in self.by_level[level]]


def _run(service, two, by_level, **kwargs):
    import asyncio

    module = sys.modules["api.transcriber"]
    module.load_two_tracks = lambda path: two
    engine = _Pyannote(by_level)
    service.get_vad = lambda mode: engine
    service.config.speaker_merge_threshold = 0
    service.config.speaker_distances = False
    result = asyncio.run(service.transcribe("m.flac", "voxtral:stub", diarize=True, tracks="mic_others", **kwargs))
    return result, engine


def _levels(mic, others):
    return np.full(RATE * 12, mic, np.float32), np.full(RATE * 12, others, np.float32)


def test_each_channel_is_diarized_and_reported(service):
    result, engine = _run(
        service, _levels(0.5, 0.2), {0.5: [_turn(0, 4)], 0.2: [_turn(4, 8), _turn(8, 12, "B")]}, num_speakers=3)
    assert result["speaker_tracks"] == {"SPEAKER_00": "mic", "SPEAKER_01": "others", "SPEAKER_02": "others"}
    assert engine.asked == [(0.5, {}), (0.2, {"num_speakers": 2})]


def test_a_silent_side_costs_nothing(service):
    result, engine = _run(service, _levels(0.5, 0.0), {0.5: [_turn(0, 6), _turn(6, 12, "B")]})
    assert set(result["speaker_tracks"].values()) == {"mic"} and len(result["speaker_tracks"]) == 2
    assert len(engine.asked) == 1


def test_a_file_with_one_channel_is_handled_as_before(service):
    result, engine = _run(service, None, {0.0: [_turn(0, 12)]})
    assert "speaker_tracks" not in result and len(engine.asked) == 1


# ── reading the file ──

@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
@pytest.mark.parametrize("extension", ["wav", "flac"])
def test_the_channels_are_read_apart(tmp_path, extension):
    pytest.importorskip("ffmpeg")
    sys.modules.pop("core.audio", None)
    from core.audio import load_audio, load_two_tracks

    path = tmp_path / "two.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", ""))
        f.writeframes(np.tile(np.array([8192, -16384], np.int16), RATE).tobytes())
    if extension == "flac":
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), str(tmp_path / "two.flac")], check=True)
        path = tmp_path / "two.flac"
    mic, others = load_two_tracks(str(path))
    assert len(mic) == len(others) == RATE
    assert mic[100] == pytest.approx(0.25) and others[100] == pytest.approx(-0.5)
    assert len(load_audio(str(path))) == RATE
    mono = tmp_path / "one.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", str(mono)], check=True)
    assert load_two_tracks(str(mono)) is None
