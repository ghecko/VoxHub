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


# ── word times ──

def _response(text, words):
    return {"text": text, "segments": [], "language": "fr", "words": [
        {"word": w, "start": s, "end": e} for w, s, e in words
    ]}


def _words(module, response, seconds=10.0):
    transcriber = module.CohereVLLMTranscriber()
    transcriber._client = object()
    sent = []
    transcriber._post_with_retries = lambda kwargs, timeout, extract: sent.append(kwargs) or extract(response)
    text, words = transcriber.transcribe_segment_words(np.zeros(int(16000 * seconds), dtype=np.float32), "fr")
    return text, words, sent[0]


def test_word_times_are_requested_and_read(cohere_vllm_module):
    text, words, sent = _words(cohere_vllm_module, _response(
        "La B300 arrive.", [("La", 0.4, 0.56), ("B300", 0.56, 1.44), ("arrive.", 1.44, 1.92)]))
    assert sent["response_format"] == "verbose_json"
    assert sent["timestamp_granularities"] == ["word"]
    assert sent["extra_body"]["transcript_mode"] == "verbatim"
    assert text == "La B300 arrive."
    assert words[1] == {"word": "B300", "start": 0.56, "end": 1.44}


def test_words_follow_the_text_however_the_server_cuts_them(cohere_vllm_module):
    # French spacing: the lone "?" belongs to the word before it
    _, words, _ = _words(cohere_vllm_module, _response(
        "c'est ça ?", [("c'", 0.0, 0.2), ("est", 0.2, 0.4), ("ça", 0.4, 0.8), ("?", 0.8, 0.88)]))
    assert [(w["word"], w["start"], w["end"]) for w in words] == [("c'est", 0.0, 0.4), ("ça ?", 0.4, 0.8)]


def test_punctuation_that_stands_alone_is_not_a_missing_word(cohere_vllm_module):
    # What vLLM returns for French: the "?" and the "-" are only in the text
    _, words, _ = _words(cohere_vllm_module, _response(
        "- C'est ça ? Oui !", [("C'est", 0.0, 0.4), ("ça", 0.4, 0.8), ("Oui", 1.2, 1.6)]))
    assert [(w["word"], w["start"], w["end"]) for w in words] == [
        ("- C'est", 0.0, 0.4), ("ça ?", 0.4, 0.8), ("Oui !", 1.2, 1.6)]


def test_the_advice_names_the_right_profile(cohere_vllm_module):
    assert cohere_vllm_module.CohereVLLMTranscriber._PROFILE_NAME == "cohere-vllm"


@pytest.mark.parametrize("words", [
    [],                                                       # language without word times
    [("bon", 0.0, 0.4)],                                      # a word is missing
    [("bon", 5.0, 5.4), ("jour", 0.2, 0.4)],                  # clock restarted (35 s windows)
    [("bon", 0.0, 0.4), ("jour", 40.0, 41.0)],                # outside the audio
    [("bon", None, None), ("jour", 0.4, 0.8)],
])
def test_word_times_that_cannot_be_trusted_go_to_the_aligner(cohere_vllm_module, words):
    text, parsed, _ = _words(cohere_vllm_module, _response("bon jour", words))
    assert text == "bon jour" and parsed is None


def test_the_reason_word_times_are_refused_is_logged(cohere_vllm_module, caplog):
    caplog.set_level("INFO")
    _words(cohere_vllm_module, _response("bon jour", [("bon", 5.0, 5.4), ("jour", 0.2, 0.4)]))
    assert "word 1 starts at 0.20s, before the previous one (5.00s)" in caplog.text
    _words(cohere_vllm_module, _response("bon jour", [("bon", 0.0, 0.4)]))
    assert "3 letters against 7" in caplog.text


def test_a_server_that_refuses_word_times_still_transcribes(cohere_vllm_module):
    transcriber, _ = _transcriber(cohere_vllm_module)

    class BadRequest(Exception):
        status_code = 400

    def post(kwargs, timeout, extract=None):
        if kwargs["response_format"] == "verbose_json":
            raise BadRequest("verbose_json is not supported")
        return "bonjour"

    transcriber._post_with_retries = post
    assert transcriber.transcribe_segment_words(np.zeros(16000, dtype=np.float32)) == ("bonjour", None)
    assert transcriber.supports_word_timestamps is False


def test_a_server_that_breaks_on_word_times_is_asked_for_text(cohere_vllm_module):
    transcriber, _ = _transcriber(cohere_vllm_module)

    class ServerError(Exception):
        status_code = 500

    asked = []

    def post(kwargs, timeout, extract=None):
        asked.append(kwargs["response_format"])
        if kwargs["response_format"] == "verbose_json":
            raise RuntimeError("failed after 3 attempts") from ServerError()
        return "bonjour"

    transcriber._post_with_retries = post
    audio = np.zeros(16000, dtype=np.float32)
    assert transcriber.transcribe_segment_words(audio) == ("bonjour", None)
    assert transcriber.supports_word_timestamps is True  # once can be bad luck
    assert transcriber.transcribe_segment_words(audio) == ("bonjour", None)
    assert transcriber.supports_word_timestamps is False
    assert asked == ["verbose_json", "json"] * 2


def test_an_unreachable_server_is_not_asked_twice(cohere_vllm_module):
    transcriber, _ = _transcriber(cohere_vllm_module)
    calls = []

    def post(kwargs, timeout, extract=None):
        calls.append(1)
        raise RuntimeError("failed after 3 attempts") from ConnectionError("refused")

    transcriber._post_with_retries = post
    with pytest.raises(RuntimeError):
        transcriber.transcribe_segment_words(np.zeros(16000, dtype=np.float32))
    assert len(calls) == 1
