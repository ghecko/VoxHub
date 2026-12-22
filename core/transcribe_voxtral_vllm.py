"""
Voxtral transcription via a remote vLLM OpenAI-compatible server.

This backend does NOT load the Voxtral model into the VoxHub process.
Instead, it forwards each segment to a vLLM HTTP server that already has
the model resident in GPU memory. Typical deployment: the ``voxtral-vllm``
service in ``docker-compose.yaml`` (activated with ``--profile vllm``).

Why a separate backend?
-----------------------
The transformers ``VoxtralTranscriber`` is convenient for development and
low-traffic setups, but vLLM ships a PagedAttention + continuous-batching
server that is typically 3–10x faster on Voxtral under load. Both coexist:
users pick which one by selecting the model key in ``models.yaml``
(``voxtral:mini-3b`` vs ``voxtral:mini-3b-vllm``).

Memory footprint
----------------
Zero on the VoxHub Python side: this class holds only an OpenAI HTTP client.
The actual Voxtral weights live in the vllm container. See the README for
details on enabling / disabling the vllm compose profile.

Endpoint
--------
We call ``POST {base_url}/audio/transcriptions`` — the OpenAI-compatible
transcription endpoint that vLLM mainline exposes for audio LLMs including
Voxtral. The realtime WebSocket (``/v1/realtime``) is NOT used here; that
path is reserved for future streaming support.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
import wave
from collections import Counter
from typing import List, Optional

import numpy as np

from core.base import BaseTranscriber

logger = logging.getLogger(__name__)

# Default connection parameters. Overridable per-instance via constructor
# or globally via environment variables (useful for docker-compose).
_DEFAULT_BASE_URL = os.environ.get(
    "VOXTRAL_VLLM_URL", "http://voxtral-vllm:8000/v1"
)
_DEFAULT_TIMEOUT = float(os.environ.get("VOXTRAL_VLLM_TIMEOUT", "120"))
_DEFAULT_RETRIES = int(os.environ.get("VOXTRAL_VLLM_RETRIES", "3"))

# Per-segment generation budget. Voxtral on a clean speech segment generates
# roughly 5–12 tokens per second of audio (the spread covers languages with
# different token-per-syllable ratios + occasional code-switch). We cap at
# ~15 tok/s so a normal segment is unaffected, but a hallucinating segment
# (model stuck in a repetition loop on noise/silence/music) hits the ceiling
# in seconds instead of running until vLLM's own default limit (~5k tokens,
# ~2 minutes at 48 tok/s). Tunable via env for unusual deployments.
_TOKENS_PER_SECOND_BUDGET = float(
    os.environ.get("VOXTRAL_VLLM_TOKENS_PER_SECOND", "15")
)
_MIN_MAX_TOKENS = int(os.environ.get("VOXTRAL_VLLM_MIN_MAX_TOKENS", "64"))

# Per-segment HTTP timeout. vLLM silently ignores ``max_tokens`` on the
# /v1/audio/transcriptions endpoint (its TranscriptionRequest names the
# field ``max_completion_tokens``, which we now send as well), so on builds
# that honour neither, the only reliable way to abort a stuck/looping
# segment is at the HTTP layer. We compute a duration-aware
# ceiling: max(MIN, duration_s * MULT). For a 15s segment with MULT=3 the
# ceiling is 45s, well above the few seconds a clean segment actually
# needs but well below the ~120s a stuck one would otherwise burn. On
# timeout we drop the segment without retrying — retrying a stuck loop
# just multiplies GPU time without changing the outcome.
_SEGMENT_TIMEOUT_MULT = float(
    os.environ.get("VOXTRAL_VLLM_SEGMENT_TIMEOUT_MULT", "3.0")
)
_SEGMENT_MIN_TIMEOUT = float(
    os.environ.get("VOXTRAL_VLLM_SEGMENT_MIN_TIMEOUT", "15")
)

# Repetition guard. Voxtral's failure mode on noisy chunks is to loop on a
# short n-gram ("merci. merci. merci…", "you. you. you…"). When the most
# common 3-gram dominates the output above this fraction, we treat the
# segment as garbage and drop it.
_REPETITION_NGRAM = int(os.environ.get("VOXTRAL_VLLM_REPETITION_NGRAM", "3"))
_REPETITION_THRESHOLD = float(
    os.environ.get("VOXTRAL_VLLM_REPETITION_THRESHOLD", "0.35")
)
_REPETITION_MIN_TOKENS = int(
    os.environ.get("VOXTRAL_VLLM_REPETITION_MIN_TOKENS", "12")
)


def _looks_repetitive(
    text: str,
    ngram: int = _REPETITION_NGRAM,
    threshold: float = _REPETITION_THRESHOLD,
    min_tokens: int = _REPETITION_MIN_TOKENS,
) -> bool:
    """Return True when *text* looks like a Voxtral repetition-loop artefact.

    We tokenise on whitespace (cheap, language-agnostic enough for the
    failure modes we see in practice) and check whether the most common
    n-gram exceeds *threshold* of all n-grams. Short outputs are exempt:
    a 4-word "Merci beaucoup, à bientôt." would otherwise trip the check.
    """
    if not text:
        return False
    tokens = text.split()
    if len(tokens) < max(min_tokens, ngram * 4):
        return False
    grams = [
        " ".join(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)
    ]
    if not grams:
        return False
    _, count = Counter(grams).most_common(1)[0]
    return (count / len(grams)) > threshold


def _ndarray_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Serialise a mono float32 np.ndarray to WAV-in-memory (16-bit PCM).

    vLLM's ``/v1/audio/transcriptions`` handler uses soundfile under the
    hood, so any of WAV/FLAC/OGG would work — we use WAV for zero-dep
    encoding and because it matches what the OpenAI client would upload.
    """
    if audio.dtype != np.int16:
        # Clip to [-1, 1] then scale — same recipe as the existing core/audio
        # loader uses on the decode side.
        clipped = np.clip(audio, -1.0, 1.0)
        audio_i16 = (clipped * 32767.0).astype(np.int16)
    else:
        audio_i16 = audio

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_i16.tobytes())
    return buf.getvalue()


class VoxtralVLLMTranscriber(BaseTranscriber):
    """Voxtral ASR via a remote vLLM server.

    Args mirror the transformers-based ``VoxtralTranscriber`` where
    possible, so swapping between backends in ``models.yaml`` requires no
    other code changes.

    Parameters
    ----------
    model_id:
        HuggingFace model id. Must match what the vLLM server was started
        with (``--model mistralai/Voxtral-Mini-3B-2507`` etc.).
    base_url:
        vLLM server root + ``/v1`` (OpenAI-compatible path prefix).
    api_key:
        Only required if you started vLLM with ``--api-key``. vLLM accepts
        any non-empty string otherwise, so we pass ``"EMPTY"`` by default.
    timeout, max_retries:
        HTTP tuning. Defaults are intentionally generous because the
        vllm container may take 30–60s to warm up on first request.
    sample_rate:
        Input sample rate of the ``audio`` arrays this transcriber will
        receive. VoxHub always pre-resamples to 16 kHz upstream, so the
        default rarely needs to change.
    """

    _SERVICE_NAME = "voxtral-vllm"
    _PROFILE_NAME = "vllm"

    def __init__(
        self,
        model_id: str = "mistralai/Voxtral-Mini-3B-2507",
        device: str = "auto",  # kept for API compatibility; ignored
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = _DEFAULT_RETRIES,
        sample_rate: int = 16000,
        language: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model_id=model_id, device=device, language=language)
        self.base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("VOXTRAL_VLLM_API_KEY", "EMPTY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.sample_rate = sample_rate

        # Voxtral supports context-carry semantically (via the `prompt` field
        # on the transcription endpoint). We keep it enabled so the
        # orchestration layer in api/transcriber.py passes context through.
        self.supports_context_carry = True

        # Tells the orchestrator this backend is an HTTP client: several
        # chunks can be in flight at once and vLLM will batch them.
        self.is_remote = True

        # Voxtral loops on noise. _looks_repetitive() below drops an output that
        # is mostly a short loop; the orchestrator also cuts a loop that comes
        # after good text or whose period is a whole sentence.
        self.guard_tail_loops = True

        # Lazy-created OpenAI client
        self._client = None

        # Silently drop unknown kwargs (flash_attn, compile_model, precision…)
        # so that the same model_kwargs payload the API service builds for
        # the transformers backend also works here.
        if kwargs:
            logger.debug(
                "VoxtralVLLMTranscriber: ignoring backend-specific kwargs %s",
                list(kwargs.keys()),
            )

    # ── Lifecycle ──────────────────────────────────────────────────────
    def load(self) -> None:
        """Initialise the HTTP client and probe the server.

        Unlike the transformers backend, ``load()`` here does NOT load any
        weights — the vLLM server already has the model in memory. We just
        verify it's reachable and that it's serving the expected model so
        we fail fast if the compose profile wasn't started.
        """
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "The vLLM backend requires the `openai` Python package. "
                "Add `openai>=1.0` to requirements.txt or install it manually."
            ) from e

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

        # Probe /models — this is cheap, does not run inference, and tells
        # us both (a) that the server is reachable and (b) which model id
        # it's actually serving. We only warn (not fail) on mismatch because
        # vLLM sometimes normalises the model id.
        try:
            models = self._client.models.list()
            served_ids = [m.id for m in getattr(models, "data", [])]
            if served_ids and self.model_id not in served_ids:
                if len(served_ids) == 1:
                    # Typical case: the compose service runs a quantised
                    # variant (e.g. RedHatAI/Voxtral-Mini-3B-2507-FP8-dynamic
                    # via VOXTRAL_VLLM_MODEL_ID) while models.yaml still names
                    # the upstream id. vLLM 404s on unknown model names, so
                    # adopt the one it actually serves instead of failing
                    # every request.
                    logger.info(
                        "vLLM server at %s serves '%s' (configured: '%s'); using the served id",
                        self.base_url, served_ids[0], self.model_id,
                    )
                    self.model_id = served_ids[0]
                else:
                    logger.warning(
                        "vLLM server at %s serves %s but this backend is configured "
                        "for %s — requests will use '%s' as the model parameter and "
                        "the server may 404 or coerce.",
                        self.base_url, served_ids, self.model_id, self.model_id,
                    )
            else:
                logger.info(
                    "vLLM backend ready: %s serving %s",
                    self.base_url, self.model_id,
                )
        except Exception as e:
            # Most likely: connection refused because the vllm service isn't
            # running. We raise a clearly-actionable message instead of letting
            # the first transcription request surface a cryptic error.
            raise RuntimeError(
                f"Cannot reach vLLM server at {self.base_url}: {e}. "
                f"Is the '{self._SERVICE_NAME}' service running? "
                f"Start it with: docker compose --profile {self._PROFILE_NAME} up -d {self._SERVICE_NAME}"
            ) from e

    # ── Inference ──────────────────────────────────────────────────────
    def transcribe_segment(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        context: Optional[str] = None,
    ) -> str:
        """Transcribe one audio chunk via the remote vLLM server."""
        if self._client is None:
            self.load()

        wav_bytes = _ndarray_to_wav_bytes(audio, self.sample_rate)

        # OpenAI-style file tuple: (filename, bytes, content_type)
        # The filename is cosmetic; vLLM/soundfile sniffs the format from the
        # bytes, but a hint never hurts.
        file_tuple = ("segment.wav", wav_bytes, "audio/wav")

        # Build kwargs. ``prompt`` is the OpenAI-documented field for
        # "optional text to guide the model's style"; for Voxtral this maps
        # to the same "text prefix" role as context= in the transformers path.
        # We request "json" rather than "text" because vLLM's Voxtral
        # transcription handler (≥ 0.19) sometimes emits JSON-encoded
        # payloads with a plain Content-Type when "text" is requested,
        # which makes the OpenAI SDK hand us the raw JSON string verbatim.
        # The "json" path lets the SDK parse into a TranscriptionResponse
        # and _extract_text() below handles both the clean and the
        # degenerate (concatenated-SSE) shapes defensively.
        # Per-segment max-tokens cap. The OpenAI SDK's
        # ``audio.transcriptions.create`` does not expose ``max_tokens`` in
        # its typed kwargs, so we tunnel it through ``extra_body``. vLLM's
        # TranscriptionRequest calls the field ``max_completion_tokens`` and
        # ignores an unknown ``max_tokens`` (it only logs "fields ... ignored"),
        # so both spellings are sent: without an effective cap a looping
        # segment generates up to --max-model-len and is only stopped by the
        # HTTP timeout below (3x the audio duration).
        # See module-level _TOKENS_PER_SECOND_BUDGET for the rationale.
        duration_s = len(audio) / self.sample_rate
        max_tokens = max(
            _MIN_MAX_TOKENS, int(duration_s * _TOKENS_PER_SECOND_BUDGET)
        )
        # See _SEGMENT_TIMEOUT_MULT for why we override the client-wide
        # default per call.
        segment_timeout = max(
            _SEGMENT_MIN_TIMEOUT, duration_s * _SEGMENT_TIMEOUT_MULT
        )

        # Decoding params chosen to suppress the LM-prior fallback that makes
        # Voxtral emit "I'm sorry, I can't help with that" / "Could you please
        # clarify…" boilerplate when the audio embedding is ambiguous (silence,
        # noise, very short utterance). Voxtral's decoder is a Mistral instruct
        # LLM, so on low-information audio it reverts to its RLHF prior unless
        # we explicitly constrain decoding:
        #   - temperature=0.0          deterministic decoding, no sampling drift
        #   - repetition_penalty=1.1   gentle penalty against the looping mode
        #                              that complements the post-hoc
        #                              _looks_repetitive() guard below
        # Tunable via env for unusual deployments.
        _temperature = float(os.environ.get("VOXTRAL_VLLM_TEMPERATURE", "0.0"))
        _repetition_penalty = float(
            os.environ.get("VOXTRAL_VLLM_REPETITION_PENALTY", "1.1")
        )
        kwargs = {
            "file": file_tuple,
            "model": self.model_id,
            "response_format": "json",
            "extra_body": {
                "max_tokens": max_tokens,
                "max_completion_tokens": max_tokens,
                "temperature": _temperature,
                "repetition_penalty": _repetition_penalty,
            },
        }
        # Only forward the language hint when we actually have one;
        # passing language="" or "auto" confuses some vLLM builds.
        if language and language.lower() != "auto":
            kwargs["language"] = language
        if context:
            # Trim: Voxtral's style-prompt window is small, and passing
            # multi-paragraph context risks exceeding it silently.
            kwargs["prompt"] = " ".join(context.split()[-30:])

        text = self._post_with_retries(kwargs, timeout=segment_timeout)
        text = text.strip()

        # Repetition guard. If Voxtral got stuck in a loop on this chunk,
        # the output is dominated by one repeated n-gram ("you. you. you…").
        # We drop it: api/transcriber.py treats an empty string as "skip
        # this segment" via its `if not text or not text.strip(): continue`
        # check, so the file as a whole still completes.
        if _looks_repetitive(text):
            logger.warning(
                "Voxtral output for a %.1fs segment looks repetitive (max_tokens=%d); "
                "dropping. Snippet: %r",
                duration_s,
                max_tokens,
                text[:120],
            )
            return ""

        return text

    def transcribe_batch(self, audio_segments: List[np.ndarray]) -> List[str]:
        """Sequential for now — vLLM will still batch internally across
        concurrent requests, but true client-side batching on this endpoint
        is not part of the OpenAI spec. If you need maximum throughput,
        fire multiple requests concurrently upstream."""
        if not audio_segments:
            return []
        return [self.transcribe_segment(seg) for seg in audio_segments]

    # ── Internal helpers ───────────────────────────────────────────────
    def _post_with_retries(
        self, kwargs: dict, *, timeout: Optional[float] = None, extract=None
    ):
        """POST the transcription request with simple exponential backoff.

        On HTTP-level timeouts we DO NOT retry: a stuck / looping Voxtral
        segment will time out the same way every time, and retrying just
        burns more GPU time. We return "" instead, which api/transcriber.py
        treats as "skip this segment" via its existing empty-text guard.

        We retry on connection errors and 5xx-shaped exceptions. 4xx errors
        (bad model id, malformed audio) are re-raised immediately since
        they won't be fixed by retrying.

        ``extract`` turns the response into the return value (default: its
        plain text).
        """
        # Lazy import to avoid a hard dep on the openai package at module
        # load time — the rest of the file already pays for it on first
        # request via load(), so this is just for the exception class.
        from openai import APITimeoutError

        effective_timeout = timeout if timeout is not None else self.timeout
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.audio.transcriptions.create(
                    timeout=effective_timeout, **kwargs
                )
                return (extract or self._extract_text)(resp)
            except APITimeoutError as e:
                # Hard timeout → almost certainly a Voxtral hallucination loop.
                # Drop the segment, do not retry, do not raise.
                logger.warning(
                    "vLLM transcription timed out after %.1fs — dropping segment "
                    "(attempt %d). %s",
                    effective_timeout, attempt, e,
                )
                return ""
            except Exception as e:
                last_err = e
                # Fail fast on client-side errors (wrong model, auth…):
                status_code = getattr(e, "status_code", None)
                if status_code is not None and 400 <= status_code < 500:
                    raise
                if attempt >= self.max_retries:
                    break
                backoff = min(2 ** (attempt - 1), 8)
                logger.warning(
                    "vLLM transcription failed (attempt %d/%d): %s — retrying in %ds",
                    attempt, self.max_retries, e, backoff,
                )
                time.sleep(backoff)

        raise RuntimeError(
            f"vLLM transcription failed after {self.max_retries} attempts: {last_err}"
        ) from last_err

    @staticmethod
    def _extract_text(resp) -> str:
        """Pull the plain transcription out of whatever shape vLLM returned.

        Normal case: the OpenAI SDK parses the JSON body into a
        ``TranscriptionResponse`` with a ``.text`` attribute.

        Degenerate case (observed on vLLM 0.19.x dev with Voxtral): the
        server streams N small JSON envelopes of the form
        ``{"text":"…","usage":{"type":"duration","seconds":N}}`` and the
        SDK returns the raw concatenated body as a Python ``str``. Older
        code then surfaced that JSON-as-string straight into the UI,
        producing lines like::

            {"text":"Hello","usage":{...}} {"text":"world","usage":{...}}

        We handle both: dict/object → ``.text``; string → try JSON-parse,
        walking multiple concatenated JSON values if present, and
        fall back to returning the trimmed string otherwise.
        """
        # OpenAI SDK object with .text
        text_attr = getattr(resp, "text", None)
        if isinstance(text_attr, str):
            return text_attr

        # Dict (if someone passed in the raw response.json())
        if isinstance(resp, dict) and isinstance(resp.get("text"), str):
            return resp["text"]

        # Plain string — either clean text or JSON-wrapped chunks
        if isinstance(resp, str):
            stripped = resp.strip()
            if not stripped:
                return ""
            if not (stripped.startswith("{") or stripped.startswith("[")):
                return stripped
            decoder = json.JSONDecoder()
            texts: List[str] = []
            idx = 0
            n = len(stripped)
            while idx < n:
                while idx < n and stripped[idx].isspace():
                    idx += 1
                if idx >= n:
                    break
                try:
                    obj, end = decoder.raw_decode(stripped, idx)
                except json.JSONDecodeError:
                    return " ".join(texts).strip() if texts else stripped
                idx = end
                if isinstance(obj, dict):
                    t = obj.get("text")
                    if isinstance(t, str) and t:
                        texts.append(t)
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            t = item.get("text")
                            if isinstance(t, str) and t:
                                texts.append(t)
            return " ".join(texts).strip() if texts else stripped

        return ""
