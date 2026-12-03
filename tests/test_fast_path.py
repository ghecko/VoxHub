"""The ``align=false`` fast path and the per-stage timings.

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
    def detect(self, audio, sampling_rate=16000):
        return [{"start": 0.5, "end": len(audio) / sampling_rate - 0.5}]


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
    stub("core.audio", load_audio=lambda path: np.zeros(16000 * SECONDS, dtype=np.float32))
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
    svc._chunk_vad = _ChunkVad()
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
