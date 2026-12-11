"""Cohere Transcribe 2 backend using Hugging Face Transformers.

Cohere Transcribe 2 supports 14 languages, automatic language detection and
``verbatim`` / ``clean`` transcript modes. It does not accept free-form
prompts or diarize speakers; VoxHub's existing diarization and alignment
pipeline therefore stays in charge of those steps.
"""

from typing import Optional

import numpy as np
import torch

from core.base import BaseTranscriber
from core.platform import detect_platform, get_optimal_device_map


_TRANSCRIPT_MODES = ("verbatim", "clean")
_MIN_TRANSFORMERS = "5.27.0"


def _validate_transcript_mode(mode: str) -> str:
    if mode not in _TRANSCRIPT_MODES:
        raise ValueError(
            f"Invalid transcript_mode {mode!r}; expected one of {', '.join(_TRANSCRIPT_MODES)}"
        )
    return mode


class CohereTranscriber(BaseTranscriber):
    """In-process Cohere Transcribe 2 backend."""

    def __init__(
        self,
        model_id: str = "CohereLabs/cohere-transcribe-2.0",
        device: str = "auto",
        language: Optional[str] = None,
        transcript_mode: str = "verbatim",
        torch_dtype: Optional[str] = None,
        attn_implementation: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model_id, device, language=language)
        self.transcript_mode = _validate_transcript_mode(transcript_mode)
        self.supports_transcript_mode = True
        self._dtype_override = torch_dtype
        self.attn_implementation = attn_implementation
        self.model = None
        self.processor = None
        self.platform = None

    def load(self):
        from packaging.version import Version
        import transformers
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if Version(transformers.__version__) < Version(_MIN_TRANSFORMERS):
            raise RuntimeError(
                f"Cohere Transcribe 2 requires transformers>={_MIN_TRANSFORMERS} "
                f"and Python >= 3.11 (found transformers {transformers.__version__})."
            )

        self.platform = detect_platform() if self.device == "auto" else str(self.device)
        device_map = get_optimal_device_map(self.platform)
        if self._dtype_override in ("bfloat16", "bf16"):
            torch_dtype = torch.bfloat16
        elif self._dtype_override in ("float16", "fp16"):
            torch_dtype = torch.float16
        elif self._dtype_override in ("float32", "fp32") or self.platform == "cpu":
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.bfloat16

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        load_kwargs = {
            "dtype": torch_dtype,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if self.attn_implementation:
            load_kwargs["attn_implementation"] = self.attn_implementation
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, **load_kwargs
        )
        self.model.eval()

    def transcribe_segment(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        context: Optional[str] = None,
        transcript_mode: Optional[str] = None,
    ) -> str:
        if self.model is None or self.processor is None:
            raise RuntimeError("CohereTranscriber: call load() before transcribe_segment().")

        target_language = language or self.language
        if target_language and target_language.lower() == "auto":
            target_language = None
        mode = _validate_transcript_mode(transcript_mode or self.transcript_mode)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=0)

        inputs = self.processor.apply_transcription_request(
            audio=audio,
            language=target_language,
            transcript_mode=mode,
        )
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            outputs = self.model.generate(**inputs)

        return self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0].strip()
