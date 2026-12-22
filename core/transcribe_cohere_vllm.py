"""Cohere Transcribe 2 served by vLLM's OpenAI-compatible API."""

from __future__ import annotations

import logging
import math
import os
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.align import split_words
from core.transcribe_cohere import _validate_transcript_mode
from core.transcribe_voxtral_vllm import (
    VoxtralVLLMTranscriber,
    _MIN_MAX_TOKENS,
    _SEGMENT_MIN_TIMEOUT,
    _SEGMENT_TIMEOUT_MULT,
    _TOKENS_PER_SECOND_BUDGET,
    _ndarray_to_wav_bytes,
)

logger = logging.getLogger(__name__)

# The model times words on an 80 ms grid: neighbours may overlap by a step.
_TIME_TOLERANCE = 0.25
# Server errors in a row, on requests that pass without word times, before
# word times are no longer asked for.
_MAX_TIMING_ERRORS = 2


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c.isalnum())


def parse_words(resp, text: str, duration: float, why: Optional[List[str]] = None) -> Optional[List[Dict]]:
    """Word times of a ``verbose_json`` response, or None when unusable.

    vLLM returns ``words`` at the top level (``segments`` is empty), each with
    ``word``, ``start`` and ``end`` in seconds. They replace the forced aligner,
    so they are only trusted when they are complete: they spell the same text
    (letters and digits: a punctuation mark that stands alone, as in "ça ?", is
    in the text and not among the words), stay inside the audio and never go back in time (which is also what times
    counted from the start of each internal 35 s window would look like).
    ``None`` sends the chunk to the CTC aligner instead; ``why``, when given,
    receives the reason.
    """
    def refuse(reason: str) -> None:
        if why is not None:
            why.append(reason)

    timed: List[Tuple[str, float, float]] = []
    previous = 0.0
    for item in _field(resp, "words") or []:
        letters = _letters(str(_field(item, "word") or ""))
        if not letters:
            continue
        try:
            start, end = float(_field(item, "start")), float(_field(item, "end"))
        except (TypeError, ValueError):
            return refuse(f"word {len(timed)} has no time")
        if not (math.isfinite(start) and math.isfinite(end)):
            return refuse(f"word {len(timed)} has no time")
        if start < previous - _TIME_TOLERANCE:
            return refuse(f"word {len(timed)} starts at {start:.2f}s, before the previous one ({previous:.2f}s)")
        if end < start:
            return refuse(f"word {len(timed)} ends before it starts ({start:.2f}-{end:.2f}s)")
        if end > duration + _TIME_TOLERANCE:
            return refuse(f"word {len(timed)} ends at {end:.2f}s, after the audio ({duration:.2f}s)")
        start = min(max(start, previous), duration)
        timed.append((letters, start, max(start, min(end, duration))))
        previous = start
    if not timed:
        return refuse("no word returned")
    spelled, expected = "".join(w for w, _, _ in timed), _letters(text)
    if spelled != expected:
        at = next((i for i, (a, b) in enumerate(zip(spelled, expected)) if a != b), min(len(spelled), len(expected)))
        return refuse(
            f"the words do not spell the text: {len(spelled)} letters against {len(expected)}, "
            f"different from letter {at}"
        )

    # The words of the text as VoxHub splits them ("ça ?" is one word), each
    # taking its times from the letters it is made of.
    letter_times = [(s, e) for w, s, e in timed for _ in w]
    words, at = [], 0
    for token in split_words(text):
        size = len(_letters(token))
        words.append({"word": token, "start": letter_times[at][0], "end": letter_times[at + size - 1][1]})
        at += size
    return words


class CohereVLLMTranscriber(VoxtralVLLMTranscriber):
    """Remote Cohere ASR with native ``verbatim`` / ``clean`` modes.

    The HTTP transport and retry logic are shared with the Voxtral vLLM
    backend. Cohere does not accept free-form prompts, and Voxtral's
    repetition guard is deliberately not applied: repetitions are legitimate
    output in verbatim mode.
    """

    _SERVICE_NAME = "cohere-vllm"
    _PROFILE_NAME = "cohere-vllm"

    def __init__(
        self,
        model_id: str = "CohereLabs/cohere-transcribe-2.0-vllm",
        device: str = "auto",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        sample_rate: int = 16000,
        language: Optional[str] = None,
        transcript_mode: str = "verbatim",
        **kwargs,
    ):
        super().__init__(
            model_id=model_id,
            device=device,
            base_url=base_url or os.environ.get(
                "COHERE_VLLM_URL", "http://cohere-vllm:8000/v1"
            ),
            api_key=api_key or os.environ.get("COHERE_VLLM_API_KEY", "EMPTY"),
            timeout=timeout or float(os.environ.get("COHERE_VLLM_TIMEOUT", "120")),
            max_retries=max_retries or int(os.environ.get("COHERE_VLLM_RETRIES", "3")),
            sample_rate=sample_rate,
            language=language,
            **kwargs,
        )
        self.transcript_mode = _validate_transcript_mode(transcript_mode)
        self.supports_transcript_mode = True
        self.supports_context_carry = False
        self.guard_tail_loops = False
        self.supports_word_timestamps = True
        self._timing_errors = 0

    def _request(self, audio, language, transcript_mode) -> Tuple[dict, float]:
        """Arguments of the transcription call and its timeout."""
        mode = _validate_transcript_mode(transcript_mode or self.transcript_mode)
        duration_s = len(audio) / self.sample_rate
        max_tokens = max(_MIN_MAX_TOKENS, int(duration_s * _TOKENS_PER_SECOND_BUDGET))
        segment_timeout = max(_SEGMENT_MIN_TIMEOUT, duration_s * _SEGMENT_TIMEOUT_MULT)
        kwargs = {
            "file": ("segment.wav", _ndarray_to_wav_bytes(audio, self.sample_rate), "audio/wav"),
            "model": self.model_id,
            "response_format": "json",
            "extra_body": {
                "max_tokens": max_tokens,
                "max_completion_tokens": max_tokens,
                "temperature": 0.0,
                "transcript_mode": mode,
            },
        }
        target_language = language or self.language
        if target_language and target_language.lower() != "auto":
            kwargs["language"] = target_language
        return kwargs, segment_timeout

    def transcribe_segment(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        context: Optional[str] = None,
        transcript_mode: Optional[str] = None,
    ) -> str:
        if self._client is None:
            self.load()
        kwargs, timeout = self._request(audio, language, transcript_mode)
        return self._post_with_retries(kwargs, timeout=timeout).strip()

    def transcribe_segment_words(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        context: Optional[str] = None,
        transcript_mode: Optional[str] = None,
    ) -> Tuple[str, Optional[List[Dict]]]:
        """``(text, words)``: the transcript and the model's own word times.

        ``words`` is ``[{word, start, end}]`` in seconds from the start of
        *audio*, or None when the server gave none that can be trusted (see
        :func:`parse_words`): the text is still good, it just needs aligning.
        """
        if self._client is None:
            self.load()
        kwargs, timeout = self._request(audio, language, transcript_mode)
        kwargs["response_format"] = "verbose_json"
        kwargs["timestamp_granularities"] = ["word"]
        duration = len(audio) / self.sample_rate

        def extract(resp):
            text = self._extract_text(resp).strip()
            why: List[str] = []
            words = parse_words(resp, text, duration, why) if text else []
            if words is None:
                logger.info(
                    "Cohere's word times not used for a %.1fs chunk (%d words returned), the CTC aligner "
                    "takes over: %s", duration, len(_field(resp, "words") or []), "; ".join(why),
                )
            return text, words

        try:
            # A timeout comes back as "" (nothing to align either)
            result = self._post_with_retries(kwargs, timeout=timeout, extract=extract) or ("", [])
            self._timing_errors = 0
            return result
        except Exception as e:
            # The retries wrap a server error in their own exception
            status = getattr(e, "status_code", None) or getattr(e.__cause__, "status_code", None)
            if status not in (400, 404, 422) and not (status or 0) >= 500:
                raise  # unreachable, wrong key...: plain text would fail as well
            # A server that refuses the option (another image, an older
            # model) or breaks on it still transcribes: ask for plain text,
            # now, and from now on if that is what it always does.
            text = self.transcribe_segment(audio, language, context, transcript_mode)
            self._timing_errors += 1
            if status < 500 or self._timing_errors >= _MAX_TIMING_ERRORS:
                self.supports_word_timestamps = False
            logger.warning(
                "The server at %s answers %s to word timestamps (%s): the CTC aligner takes over%s",
                self.base_url, status, e, "" if self.supports_word_timestamps else " from now on",
            )
            return text, None
