"""What the wordalign pipeline does when something goes wrong, and which
clock times the words. The service is real, the models are stubs (see the
``service`` fixture of test_fast_path)."""
import asyncio
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
np = pytest.importorskip("numpy")

from test_fast_path import _Aligner, _Transcriber, service  # noqa: E402,F401

MINUTE = 60
LOOP = " merci." * 40


class _Vad:
    """One speech region per minute."""

    def detect(self, audio, sampling_rate=16000):
        return [{"start": i + 0.5, "end": i + 58.0} for i in range(0, len(audio) // sampling_rate, MINUTE)]


class _Scripted(_Transcriber):
    """Answers with ``say(call number, seconds of audio)``."""

    def __init__(self, say):
        self.say, self.calls, self.lock = say, 0, threading.Lock()

    def transcribe_segment(self, audio, language=None, context=None):
        with self.lock:
            self.calls += 1
            n = self.calls
        return self.say(n, len(audio) / 16000)


class _Timed(_Scripted):
    supports_word_timestamps = True
    untimed = ()

    def transcribe_segment_words(self, audio, language=None, context=None):
        text = self.transcribe_segment(audio)
        if self.calls in self.untimed:
            return text, None
        return text, [{"word": w, "start": 1.0 + i, "end": 1.5 + i} for i, w in enumerate(text.split())]


def _run(service, transcriber, minutes=5, **kwargs):
    sys.modules["api.transcriber"].load_audio = lambda path: np.repeat(
        np.arange(minutes, dtype=np.float32), 16000 * MINUTE)  # every sample is the number of its minute
    service.config.transcribe_concurrency = 1
    service.config.chunk_max_duration = 70.0  # one chunk per minute, up to the last
    service._models["asr"] = transcriber
    service._chunk_vad = _Vad()
    kwargs.setdefault("diarize", False)
    return asyncio.run(service.transcribe("meeting.wav", "asr", **kwargs))


# ── speech without text ──

class _DeafInTheSecondMinute(_Transcriber):
    """Hears nothing between 60 and 120 s, however the audio is cut."""

    def transcribe_segment(self, audio, language=None, context=None):
        return "" if round(float(audio[len(audio) // 2])) == 1 else "bonjour."


def test_a_chunk_without_text_is_reported(service):
    result = _run(service, _DeafInTheSecondMinute())
    assert [x["reason"] for x in result["untranscribed"]] == ["no_text"]
    span = result["untranscribed"][0]
    assert 59 <= span["start"] <= 61 and 117 <= span["end"] <= 119
    assert any("not transcribed: 60" in w for w in result["warnings"])


def test_a_complete_transcript_reports_nothing(service):
    result = _run(service, _Scripted(lambda n, s: "bonjour."))
    assert "untranscribed" not in result and result["warnings"] == []


def test_one_failed_chunk_does_not_lose_the_meeting(service):
    def say(n, seconds):
        if n == 3:
            raise RuntimeError("vLLM 500")
        return "bonjour."

    result = _run(service, _Scripted(say), minutes=10)
    assert len(result["segments"]) == 9
    assert [x["reason"] for x in result["untranscribed"]] == ["error"]


def test_too_many_failures_still_fail_the_request_and_stop_early(service):
    def say(n, seconds):
        if n > 2:
            raise RuntimeError("vLLM is gone")
        return "bonjour."

    asr = _Scripted(say)
    with pytest.raises(RuntimeError, match="vLLM is gone"):
        _run(service, asr, minutes=20)
    assert asr.calls <= 8  # not the 20 chunks


def test_a_single_chunk_failure_fails_the_request(service):
    def say(n, seconds):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError, match="down"):
        _run(service, _Scripted(say), minutes=1)


# ── repetition loops ──

def test_a_loop_after_good_text_is_retried_then_cut(service):
    asr = _Scripted(lambda n, s: "voici la fin de la réunion." + LOOP)
    asr.guard_tail_loops = True
    result = _run(service, asr, minutes=1)
    text = " ".join(s["text"] for s in result["segments"])
    assert asr.calls > 1
    assert text.count("réunion") >= 1 and text.count("merci.") == text.count("réunion")


def test_repetitions_are_left_alone_without_the_guard(service):
    asr = _Scripted(lambda n, s: "fin." + LOOP)
    result = _run(service, asr, minutes=1)
    assert asr.calls == 1
    assert " ".join(s["text"] for s in result["segments"]).count("merci.") == 40


# ── who times the words ──

def test_native_word_times_replace_the_aligner(service):
    result = _run(service, _Timed(lambda n, s: "bonjour à tous."), minutes=2)
    assert service._aligner.calls == 0
    assert result["word_timing"] == "native"
    words = [w for s in result["segments"] for w in s["words"]]
    assert words[0]["start"] == pytest.approx(1.0)       # first chunk starts at 0
    assert words[3]["start"] == pytest.approx(61.25)     # second one at 60.25, file time
    # No score: 0 would show as "badly aligned" in OpenHiNotes
    assert all("score" not in w for w in words)
    assert all("confidence" not in s for s in result["segments"])


def test_native_times_do_not_need_the_aligner_to_load(service):
    service._aligner, service._aligner_failed = None, True
    result = _run(service, _Timed(lambda n, s: "bonjour."), minutes=1)
    assert result["pipeline"] == "wordalign" and result["warnings"] == []


def test_a_chunk_without_usable_times_goes_to_the_aligner(service):
    asr = _Timed(lambda n, s: "bonjour.")
    asr.untimed = (2,)
    result = _run(service, asr, minutes=3)
    assert service._aligner.calls == 1
    assert result["word_timing"] == "mixed"


def test_word_timing_ctc_forces_the_aligner(service):
    result = _run(service, _Timed(lambda n, s: "bonjour."), minutes=2, word_timing="ctc")
    assert service._aligner.calls == 2 and result["word_timing"] == "ctc"


def test_word_timing_native_on_another_backend_is_a_warning(service):
    result = _run(service, _Scripted(lambda n, s: "bonjour."), minutes=1, word_timing="native")
    assert service._aligner.calls == 1
    assert any("word_timing=native ignored" in w for w in result["warnings"])


# ── diarization in the background ──

class _SlowPyannote:
    def __init__(self):
        self.finished = self.stopped = None

    def detect(self, audio, diarize=False, should_stop=None, extras=None, **hints):
        for _ in range(500):
            if should_stop():
                self.stopped = True
                raise RuntimeError("stopped")
            time.sleep(0.01)
        self.finished = True
        return []


def test_a_failed_request_stops_pyannote_before_releasing_the_slot(service):
    pyannote = _SlowPyannote()
    service.get_vad = lambda mode: pyannote

    def say(n, seconds):
        raise RuntimeError("down")

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="down"):
        _run(service, _Scripted(say), minutes=1, diarize=True)
    assert pyannote.stopped and not pyannote.finished
    assert time.monotonic() - started < 2


def test_a_job_can_be_cancelled_while_it_waits_for_pyannote(service):
    pyannote = _SlowPyannote()
    service.get_vad = lambda mode: pyannote
    service.create_job("j")
    module = sys.modules["api.transcriber"]

    def say(n, seconds):
        service.cancel_job("j")
        return "bonjour."

    with pytest.raises(module.CancelledError):
        _run(service, _Scripted(say), minutes=1, diarize=True, job_id="j")
    assert pyannote.stopped


def _two_voices(audio, diarize=False, should_stop=None, extras=None, **hints):
    extras["exclusive_turns"] = [{"start": 0.0, "end": 60.0, "speaker": "SPEAKER_01"}]
    return [{"start": 0.0, "end": 60.0, "speaker": "SPEAKER_00"}]


@pytest.mark.parametrize("exclusive, speaker", [(False, "SPEAKER_00"), (True, "SPEAKER_01")])
def test_exclusive_turns_are_returned_and_used_when_asked(service, exclusive, speaker):
    service.get_vad = lambda mode: type("P", (), {"detect": staticmethod(_two_voices)})
    service.config.exclusive_turns = exclusive
    result = _run(service, _Scripted(lambda n, s: "bonjour."), minutes=1, diarize=True)
    assert {s["speaker"] for s in result["segments"]} == {speaker}
    assert result["diarization"][0]["speaker"] == "SPEAKER_00"
    assert result["diarization_exclusive"][0]["speaker"] == "SPEAKER_01"
