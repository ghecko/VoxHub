"""The ``align=false`` fast path, its own lane beside the main queue, and the
per-stage timings.

``TranscriptionService`` is exercised for real; only the heavy modules it
imports (torch, the VAD stack, the language probe, the model registry, the
audio loader) are replaced by stubs, so this runs without a GPU or weights.
"""
import asyncio
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

np = pytest.importorskip("numpy")
pytest.importorskip("pydantic_settings")

TEXT = "Bonjour tout le monde. Ceci est un test de dictée."
SECONDS = 12


class _Transcriber:
    is_remote = True
    supports_context_carry = False
    supports_context_bias = False

    def transcribe_segment(self, audio, language=None, context=None):
        return TEXT


class _ChunkVad:
    def __init__(self):
        self.calls = 0

    def detect(self, audio, sampling_rate=16000):
        self.calls += 1
        return [{"start": 0.5, "end": len(audio) / sampling_rate - 0.5}]


class _InProcessTranscriber(_Transcriber):
    is_remote = False


class _ModeTranscriber(_Transcriber):
    is_remote = False
    supports_transcript_mode = True
    transcript_mode = "verbatim"

    def __init__(self):
        self.received_modes = []

    def transcribe_segment(self, audio, language=None, context=None, transcript_mode=None):
        self.received_modes.append(transcript_mode)
        return TEXT


class _Aligner:
    def __init__(self):
        self.calls = 0

    def align(self, audio, text, offset=0.0):
        self.calls += 1
        words = text.split()
        return [
            {"word": w, "start": offset + i, "end": offset + i + 0.5, "score": 0.9}
            for i, w in enumerate(words)
        ]


class _Detector:
    def __init__(self):
        self.calls = 0

    def detect(self, audio):
        self.calls += 1
        return "fr"


class _Pyannote:
    def detect(self, audio, diarize=False, **hints):
        return [{"start": 0.0, "end": float(SECONDS), "speaker": "SPEAKER_00"}]


@pytest.fixture
def service(monkeypatch):
    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("torch")
    stub("core.audio", load_audio=lambda path: np.zeros(16000 * SECONDS, dtype=np.float32),
         load_two_tracks=lambda path: None)
    stub(
        "core.registry",
        create_transcriber=None,
        list_supported_models=lambda **kwargs: [],
        normalize_model_spec=lambda spec: spec,
    )
    stub("core.vad", UnifiedVAD=object, SileroVAD=object)
    stub("core.segments", sanitize_segments=None, BoundaryRefiner=object)
    stub(
        "core.lang_detect",
        WhisperLanguageDetector=object,
        validate_detected_language=lambda detected, spec: detected,
    )
    monkeypatch.delitem(sys.modules, "api.transcriber", raising=False)

    from api.config import ServerConfig
    import api.transcriber as transcriber

    svc = transcriber.TranscriptionService(ServerConfig())
    svc._models["voxtral:stub"] = _Transcriber()
    svc._models["whisper:stub"] = _InProcessTranscriber()
    svc._models["cohere:stub"] = _ModeTranscriber()
    svc._chunk_vad = _ChunkVad()
    svc._fast_chunk_vad = _ChunkVad()
    svc._aligner = _Aligner()
    svc._lang_detector = _Detector()
    svc.get_vad = lambda mode: _Pyannote()
    yield svc
    sys.modules.pop("api.transcriber", None)


def _run(svc, **kwargs):
    kwargs.setdefault("model_spec", "voxtral:stub")
    kwargs.setdefault("pipeline", "wordalign")
    return asyncio.run(svc.transcribe(audio_path="dictation.wav", **kwargs))


def test_fast_path_skips_alignment_and_the_language_probe(service):
    result = _run(service, diarize=False, align=False)

    assert service._aligner.calls == 0
    assert service._lang_detector.calls == 0
    assert result["pipeline"] == "wordalign"
    assert result["language"] is None
    assert not [w for w in result["warnings"] if "align" in w]
    assert " ".join(s["text"] for s in result["segments"]) == TEXT
    words = [w for s in result["segments"] for w in s["words"]]
    assert len(words) == len(TEXT.split())
    # Evenly spread inside the chunk, flagged as not aligned (score 0).
    assert all(w["score"] == 0.0 for w in words)
    assert 0.0 <= words[0]["start"] < words[-1]["end"] <= SECONDS
    assert [w["start"] for w in words] == sorted(w["start"] for w in words)


def test_fast_path_keeps_a_language_the_caller_gave(service):
    result = _run(service, diarize=False, align=False, language="fr")
    assert result["language"] == "fr"
    assert service._lang_detector.calls == 0


def test_default_path_still_aligns_and_probes(service):
    result = _run(service, diarize=False)

    assert service._aligner.calls == 1
    assert service._lang_detector.calls == 1
    assert result["language"] == "fr"
    words = [w for s in result["segments"] for w in s["words"]]
    assert all(w["score"] == 0.9 for w in words)


def test_transcript_mode_is_forwarded_only_to_supporting_backends(service):
    result = _run(
        service, model_spec="cohere:stub", transcript_mode="clean",
        diarize=False, align=False,
    )
    assert service._models["cohere:stub"].received_modes == ["clean"]
    assert result["transcript_mode"] == "clean"

    # Older backends keep their historical signature and accept the request;
    # the unsupported option is reported instead of raising TypeError.
    result = _run(service, transcript_mode="clean", diarize=False, align=False)
    assert any("transcript_mode ignored" in w for w in result["warnings"])


def test_transcript_mode_can_be_omitted(service):
    result = _run(service, model_spec="cohere:stub", diarize=False, align=False)
    assert service._models["cohere:stub"].received_modes == [None]
    assert result["transcript_mode"] == "verbatim"


def test_align_false_is_ignored_when_diarizing(service):
    result = _run(service, diarize=True, align=False)

    assert service._aligner.calls == 1
    assert service._lang_detector.calls == 1
    assert any("align=false ignored" in w for w in result["warnings"])


def test_timings_cover_the_stages_and_add_up(service):
    for kwargs in ({"diarize": False, "align": False}, {"diarize": True}):
        timings = _run(service, **kwargs)["timings"]
        for key in ("queue", "load_audio", "model", "language", "vad", "transcribe", "align", "total"):
            assert key in timings, key
            assert timings[key] >= 0
        assert ("diarize" in timings) == kwargs["diarize"]
        assert timings["total"] >= max(v for k, v in timings.items() if k != "total")
        # The VAD says how long it waited for a thread and what CPU it used
        assert timings["vad_wait"] >= 0 and timings["vad_cpu"] >= 0
        assert timings["vad_wait"] + timings["vad_cpu"] <= timings["vad"] + 0.01


def test_verbose_json_exposes_timings(service):
    pytest.importorskip("fastapi")
    from api.config import ResponseFormat
    from api.formatters import format_transcription

    result = _run(service, diarize=False, align=False)
    body = json.loads(format_transcription(result, ResponseFormat.VERBOSE_JSON).body)
    assert body["timings"] == result["timings"]
    assert body["text"] == TEXT
    # The plain OpenAI ``json`` format stays a bare text.
    assert json.loads(format_transcription(result, ResponseFormat.JSON).body) == {"text": TEXT}


# ── The fast lane: a dictation beside the main queue ──────────────────


def _dictate(svc, **kwargs):
    kwargs.setdefault("model_spec", "voxtral:stub")
    return svc.transcribe(audio_path="dictation.wav", pipeline="wordalign", diarize=False, **kwargs)


def test_a_dictation_does_not_wait_behind_a_recording(service):
    async def scenario():
        await service._semaphore.acquire()  # a recording is being transcribed
        try:
            fast = await asyncio.wait_for(_dictate(service, align=False), 5)
            # The same request with alignment is ordinary work: it waits its turn
            ordinary = asyncio.ensure_future(_dictate(service))
            await asyncio.sleep(0.2)
            assert not ordinary.done()
        finally:
            service._semaphore.release()
        return fast, await asyncio.wait_for(ordinary, 5)

    fast, ordinary = asyncio.run(scenario())
    assert fast["timings"]["queue"] < 0.1
    assert ordinary["timings"]["queue"] >= 0.2
    assert " ".join(s["text"] for s in fast["segments"]) == TEXT


def test_the_fast_lane_has_its_own_silero(service):
    _run(service, diarize=False, align=False)
    assert (service._fast_chunk_vad.calls, service._chunk_vad.calls) == (1, 0)
    _run(service, diarize=False)
    assert (service._fast_chunk_vad.calls, service._chunk_vad.calls) == (1, 1)


def test_only_a_remote_backend_already_loaded_takes_the_fast_lane(service):
    slot = lambda spec, pipeline="wordalign", skip=True: service._slot(spec, pipeline, skip)[1]  # noqa: E731
    assert slot("voxtral:stub") is True
    # A model running in this process cannot serve two requests at once
    assert slot("whisper:stub") is False
    # Not loaded yet: loading it is the main queue's business
    assert slot("voxtral:other") is False
    # The legacy pipeline runs pyannote, and aligned requests use the aligner
    assert slot("voxtral:stub", pipeline="legacy") is False
    assert slot("voxtral:stub", skip=False) is False


def test_an_in_process_backend_waits_even_with_align_false(service):
    async def scenario():
        await service._semaphore.acquire()
        try:
            waiting = asyncio.ensure_future(_dictate(service, model_spec="whisper:stub", align=False))
            await asyncio.sleep(0.2)
            assert not waiting.done()
        finally:
            service._semaphore.release()
        return await asyncio.wait_for(waiting, 5)

    assert asyncio.run(scenario())["timings"]["queue"] >= 0.2


def test_fast_lane_can_be_switched_off(service):
    service._fast_slots = 0
    assert service._slot("voxtral:stub", "wordalign", True) == (service._semaphore, False)


def test_a_running_dictation_counts_as_busy(service):
    assert service.is_busy() is False

    async def scenario():
        await service._fast_semaphore.acquire()
        try:
            return service.is_busy()
        finally:
            service._fast_semaphore.release()

    # So the auxiliary models are not freed under a dictation
    assert asyncio.run(scenario()) is True
    assert service.is_busy() is False
