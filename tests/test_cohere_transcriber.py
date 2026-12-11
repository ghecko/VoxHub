"""Cohere Transcribe 2 backend tests with a mocked Transformers model."""
import contextlib
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np = pytest.importorskip("numpy")


@pytest.fixture
def cohere_module(monkeypatch):
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.dtype = object
    torch.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "core.transcribe_cohere", raising=False)
    monkeypatch.delitem(sys.modules, "core.platform", raising=False)
    import core.transcribe_cohere as module
    yield module
    sys.modules.pop("core.transcribe_cohere", None)
    sys.modules.pop("core.platform", None)


class _Inputs(dict):
    def __init__(self):
        super().__init__(audio_chunk_index=[(0, 0)])
        self.moves = []

    def to(self, device, dtype):
        self.moves.append((device, dtype))
        return self


class _Processor:
    def __init__(self):
        self.requests = []
        self.decodes = []

    def apply_transcription_request(self, **kwargs):
        self.requests.append(kwargs)
        return _Inputs()

    def decode(self, outputs, **kwargs):
        self.decodes.append((outputs, kwargs))
        return [" Transcript "]


class _Model:
    device = "cuda:0"
    dtype = "bfloat16"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [[1, 2, 3]]


def test_transcribe_uses_verbatim_by_default(cohere_module):
    transcriber = cohere_module.CohereTranscriber(device="cpu")
    transcriber.processor = _Processor()
    transcriber.model = _Model()

    assert transcriber.transcribe_segment(np.zeros(16000, dtype=np.float32)) == "Transcript"
    request = transcriber.processor.requests[0]
    assert request["language"] is None
    assert request["transcript_mode"] == "verbatim"
    assert transcriber.processor.decodes[0][1]["audio_chunk_index"] == [(0, 0)]


def test_transcribe_forwards_language_and_clean_mode(cohere_module):
    transcriber = cohere_module.CohereTranscriber(device="cpu")
    transcriber.processor = _Processor()
    transcriber.model = _Model()

    transcriber.transcribe_segment(
        np.zeros(16000, dtype=np.float32), language="fr", transcript_mode="clean"
    )
    request = transcriber.processor.requests[0]
    assert request["language"] == "fr"
    assert request["transcript_mode"] == "clean"
    assert transcriber.supports_transcript_mode is True


def test_auto_language_maps_to_native_detection(cohere_module):
    transcriber = cohere_module.CohereTranscriber(device="cpu")
    transcriber.processor = _Processor()
    transcriber.model = _Model()

    transcriber.transcribe_segment(np.zeros(16000, dtype=np.float32), language="auto")
    assert transcriber.processor.requests[0]["language"] is None


def test_invalid_transcript_mode_is_rejected(cohere_module):
    with pytest.raises(ValueError, match="Invalid transcript_mode"):
        cohere_module.CohereTranscriber(transcript_mode="polished")

    transcriber = cohere_module.CohereTranscriber(device="cpu")
    transcriber.processor = _Processor()
    transcriber.model = _Model()
    with pytest.raises(ValueError, match="Invalid transcript_mode"):
        transcriber.transcribe_segment(
            np.zeros(16000, dtype=np.float32), transcript_mode="polished"
        )
