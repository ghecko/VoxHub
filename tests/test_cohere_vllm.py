"""Cohere vLLM request construction, without a running server."""
import contextlib
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np = pytest.importorskip("numpy")


@pytest.fixture
def cohere_vllm_module(monkeypatch):
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.float16 = "float16"
    torch.float32 = "float32"
    torch.dtype = object
    torch.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "core.transcribe_cohere_vllm", raising=False)
    monkeypatch.delitem(sys.modules, "core.transcribe_cohere", raising=False)
    monkeypatch.delitem(sys.modules, "core.platform", raising=False)
    import core.transcribe_cohere_vllm as module
    yield module
    for name in ("core.transcribe_cohere_vllm", "core.transcribe_cohere", "core.platform"):
        sys.modules.pop(name, None)


def _transcriber(module):
    transcriber = module.CohereVLLMTranscriber()
    transcriber._client = object()  # skip the network probe in load()
    calls = []
    transcriber._post_with_retries = lambda kwargs, timeout: calls.append((kwargs, timeout)) or " text "
    return transcriber, calls


def test_clean_mode_is_sent_to_vllm(cohere_vllm_module):
    transcriber, calls = _transcriber(cohere_vllm_module)
    result = transcriber.transcribe_segment(
        np.zeros(16000, dtype=np.float32), language="fr", transcript_mode="clean"
    )

    assert result == "text"
    kwargs, timeout = calls[0]
    assert kwargs["model"] == "CohereLabs/cohere-transcribe-2.0-vllm"
    assert kwargs["language"] == "fr"
    assert kwargs["extra_body"]["transcript_mode"] == "clean"
    assert kwargs["extra_body"]["temperature"] == 0.0
    assert "repetition_penalty" not in kwargs["extra_body"]
    assert "prompt" not in kwargs
    assert timeout >= 15
    assert transcriber.supports_transcript_mode is True
    assert transcriber.supports_context_carry is False
    assert transcriber.is_remote is True


def test_verbatim_is_the_default_and_context_is_not_forwarded(cohere_vllm_module):
    transcriber, calls = _transcriber(cohere_vllm_module)
    transcriber.transcribe_segment(
        np.zeros(16000, dtype=np.float32), context="must not become a prompt"
    )
    kwargs = calls[0][0]
    assert kwargs["extra_body"]["transcript_mode"] == "verbatim"
    assert "prompt" not in kwargs


def test_invalid_mode_is_rejected_before_http(cohere_vllm_module):
    transcriber, calls = _transcriber(cohere_vllm_module)
    with pytest.raises(ValueError, match="Invalid transcript_mode"):
        transcriber.transcribe_segment(
            np.zeros(16000, dtype=np.float32), transcript_mode="polished"
        )
    assert calls == []
