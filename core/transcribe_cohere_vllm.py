"""Cohere Transcribe 2 served by vLLM's OpenAI-compatible API."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from core.transcribe_cohere import _validate_transcript_mode
from core.transcribe_voxtral_vllm import (
    VoxtralVLLMTranscriber,
    _MIN_MAX_TOKENS,
    _SEGMENT_MIN_TIMEOUT,
    _SEGMENT_TIMEOUT_MULT,
    _TOKENS_PER_SECOND_BUDGET,
    _ndarray_to_wav_bytes,
)


class CohereVLLMTranscriber(VoxtralVLLMTranscriber):
    """Remote Cohere ASR with native ``verbatim`` / ``clean`` modes.

    The HTTP transport and retry logic are shared with the Voxtral vLLM
    backend. Cohere does not accept free-form prompts, and Voxtral's
    repetition guard is deliberately not applied: repetitions are legitimate
    output in verbatim mode.
    """

    _SERVICE_NAME = "cohere-vllm"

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

    def transcribe_segment(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        context: Optional[str] = None,
        transcript_mode: Optional[str] = None,
    ) -> str:
        if self._client is None:
            self.load()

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

        return self._post_with_retries(kwargs, timeout=segment_timeout).strip()
