from enum import Enum
from typing import Optional, List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class ResponseFormat(str, Enum):
    TEXT = "text"
    JSON = "json"
    VERBOSE_JSON = "verbose_json"
    VTT_JSON = "vtt_json"
    SRT = "srt"
    VTT = "vtt"

class Device(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    ROCM = "rocm"
    AUTO = "auto"

class VadMode(str, Enum):
    SILERO = "silero"
    PYANNOTE = "pyannote"
    HYBRID = "hybrid"
    NONE = "none"


class PipelineMode(str, Enum):
    """How transcription and diarization are combined.

    legacy    — diarize first, then transcribe each speaker turn in isolation
                (original VoxHub behaviour; speaker labels are exact but the
                ASR model sees short, context-free chunks).
    wordalign — WhisperX-style: transcribe silence-bounded chunks with full
                context, run pyannote in parallel, force-align words with a
                CTC model, then attach a speaker to every word. Produces
                word timestamps and per-segment confidence.
    """
    LEGACY = "legacy"
    WORDALIGN = "wordalign"

class ServerConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOXHUB_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore"
    )

    # Core settings
    model: str = Field(default="whisper:turbo")
    device: Device = Field(default=Device.AUTO)
    vad: VadMode = Field(default=VadMode.HYBRID)
    diarize: bool = Field(default=True)
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    allow_origins: List[str] = ["*"]
    
    # Authentication
    api_key: Optional[str] = None
    
    # Hugging Face token (for pyannote/gated models)
    hf_token: Optional[str] = Field(None, alias="HF_TOKEN")
    
    # Performance
    max_concurrent: int = 1
    fast_concurrent: int = Field(
        default=2, ge=0,
        description="Dictation-style requests (align=false, no diarization, remote ASR backend) served "
                    "alongside the transcriptions counted by max_concurrent, so a dictation does not wait "
                    "behind a long recording. 0 = they queue with the others.",
    )

    # Job result retention (seconds). Completed/failed/cancelled jobs are purged after this delay.
    idle_free_seconds: int = Field(default=0, description="Free pyannote/aligner/lang-detector and empty the CUDA cache after this many idle seconds (0 = off, env VOXHUB_IDLE_FREE_SECONDS)")
    result_ttl: int = Field(default=3600, description="Seconds to keep finished job results (0 = keep forever)")

    # Hybrid VAD tuning (only used when vad=hybrid)
    # Bumped 0.35 -> 0.5 as part of the anti-hallucination work: 0.35 was
    # tuned for maximum recall (catch every utterance) but let through enough
    # noise-classified-as-speech to consistently trigger LM-prior hallucinations
    # in Voxtral on low-SNR chunks. 0.5 is Silero's documented "balanced"
    # default. The override_threshold safety net (0.8) still rescues
    # high-confidence Silero segments that Pyannote rejects.
    silero_threshold: float = Field(default=0.5, description="Silero gate sensitivity for hybrid mode")
    override_threshold: float = Field(default=0.8, description="Silero confidence to override Pyannote rejection")

    # Segment post-processing
    min_turn_duration: float = Field(default=1.5, description="Speaker turns shorter than this are absorbed (seconds)")
    refine_boundaries: bool = Field(default=False, description="Use wav2vec2 to snap boundaries to exact speech onset/offset")

    # Transcription-time segment filters. These run between VAD and the ASR
    # backend and exist to keep low-information audio chunks from reaching
    # the model — every backend we support (Whisper, Voxtral, …) hallucinates
    # boilerplate ("I'm sorry, I can't help…", "Thanks for watching", …) when
    # fed silence or near-silence, so we drop those segments up-front.
    min_segment_duration: float = Field(
        default=0.5,
        description="Skip VAD segments shorter than this (seconds). "
                    "Below ~0.5s, ASR models tend to fall back to LM priors "
                    "and emit hallucinated boilerplate.",
    )
    min_segment_rms: float = Field(
        default=0.005,
        description="Skip segments whose audio RMS is below this threshold "
                    "(float32 audio in [-1, 1]; 0.005 ≈ -46 dBFS). VAD says "
                    "'speech yes/no'; this catches the residual silence/noise "
                    "that VAD lets through. Set to 0 to disable.",
    )

    # ── Pipeline selection ─────────────────────────────────────────────
    pipeline: PipelineMode = Field(
        default=PipelineMode.WORDALIGN,
        description="legacy (diarize → transcribe turns) or wordalign "
                    "(transcribe chunks ∥ diarize → CTC align → per-word speakers)",
    )

    # wordalign: acoustic chunking (silence-bounded, speaker-agnostic)
    chunk_target_duration: float = Field(default=60.0, description="Preferred chunk length (s)")
    chunk_max_duration: float = Field(default=180.0, description="Hard ceiling on chunk length (s)")
    chunk_min_duration: float = Field(default=8.0, description="Never cut a chunk shorter than this (s)")
    chunk_edge_pad: float = Field(
        default=5.0,
        description="Extend the first/last chunk to the file edges when they start/end within this many "
        "seconds of them, so speech Silero misses at the very beginning or end is still transcribed",
    )
    chunk_silero_threshold: float = Field(default=0.4, description="Silero threshold used for chunk boundaries")

    # wordalign: how many chunks are sent to the ASR backend concurrently.
    # Only remote backends (voxtral:*-vllm) benefit — vLLM batches concurrent
    # requests. In-process transformers backends are forced to 1.
    transcribe_concurrency: int = Field(default=4, ge=1)

    # wordalign: CTC aligner. "MMS_FA" (multilingual torchaudio bundle),
    # another torchaudio bundle name, or a HF Wav2Vec2ForCTC id such as
    # "jonatasgrosman/wav2vec2-large-xlsr-53-french".
    align_model: str = Field(default="MMS_FA")
    preload_aligner: bool = Field(
        default=False,
        description="Load the CTC aligner at server startup instead of on the first wordalign request",
    )

    # wordalign: regrouping of labelled words into display segments
    segment_max_pause: float = Field(default=1.0, description="Silence (s) that starts a new segment")
    segment_max_duration: float = Field(default=30.0, description="Hard ceiling on a display segment (s)")
    native_word_times: bool = Field(
        default=True,
        description="Use the word times of ASR backends that give them (Cohere Transcribe 2 on vLLM) instead of "
        "the CTC aligner, which is then only loaded for a chunk they could not time. No effect on the "
        "other backends. Per request: word_timing=native|ctc",
    )
    max_failed_fraction: float = Field(
        default=0.2, ge=0.0, le=1.0,
        description="wordalign: when chunks fail in the ASR backend, keep the rest of the transcript as long as "
        "they hold at most this share of the speech (the holes are reported in `untranscribed`); beyond it "
        "the request fails. 0 = any failed chunk fails the request",
    )
    exclusive_turns: bool = Field(
        default=False,
        description="wordalign: label the words with pyannote's exclusive diarization (one speaker at a time) "
        "instead of the regular turns. Both are returned by verbose_json, so bench/reassign.py --turns "
        "compares them without a GPU",
    )
    word_speaker_max_gap: float = Field(
        default=1.0,
        description="A word with no overlapping speaker turn takes the nearest turn if within this many seconds",
    )
    word_speaker_min_overlap: float = Field(
        default=0.5,
        description="Below this fraction of the word covered by its best speaker (turn boundary), "
        "the word follows the neighbouring words instead of the max-overlap rule",
    )
    word_speaker_ambiguity: float = Field(
        default=0.5,
        description="When a second speaker also covers at least this fraction of the word "
        "(overlapping turns), the word follows the neighbouring words",
    )
    embedding_model: str = Field(
        default="diarization",
        description="Speaker embedding model: 'diarization' = the model the diarization pipeline clusters "
        "with (community-1: WeSpeaker ResNet34, 256-d, already loaded), or any id pyannote.audio's "
        "PretrainedSpeakerEmbedding wraps (pyannote/embedding, pyannote/wespeaker-voxceleb-resnet34-LM, "
        "speechbrain/spkrec-ecapa-voxceleb, ...). Reported as speaker_embedding_model {id, dim}; changing "
        "it invalidates every profile the consumer stored. Measured 2026-09-27 on six meetings "
        "(bench/embedding_models.py): same voice across recordings <= 0.23 vs different voices >= 0.37 "
        "for 'diarization', against 0.31 vs 0.33 for pyannote/embedding",
    )
    speaker_merge_threshold: float = Field(
        default=0.25,
        description="After diarization, merge speaker clusters whose pyannote/embedding vectors are "
        "closer than this cosine distance (one person split in two by pyannote). 0 disables. "
        "Calibrated on HiDock meetings (bench/README.md): clusters of one voice sit at 0.10-0.13 "
        "(0.28 on a degraded phone recording), clean clusters of different people at 0.35-0.48, so "
        "0.25 catches the usual split with margin; 0.3 also catches the degraded case but sits 0.05 "
        "from a different-voice pair. num_speakers / min_speakers are a floor the merge only crosses "
        "below speaker_same_voice_threshold",
    )
    speaker_same_voice_threshold: float = Field(
        default=0.20,
        description="Clusters closer than this are one voice even when num_speakers / min_speakers asks for more: "
        "given an exact count, pyannote cuts a voice in two to reach it. 0 = the count always wins",
    )
    speaker_distances: bool = Field(
        default=True,
        description="Compute the cluster distance matrix (diarization_distances in verbose_json) even when "
        "the merge is off: one pyannote/embedding pass per cluster, capped at 60 s each. Needed to "
        "calibrate speaker_merge_threshold; turn off to save that pass in production",
    )
    word_speaker_continuity_window: float = Field(
        default=2.0,
        description="How far (s) to look for a confidently labelled neighbour when resolving such words; 0 disables",
    )

    # Transcription settings (from main.py)
    precision: str = "auto"
    flash_attn: bool = False
    compile_model: bool = False

    # Automatic language detection. When the request has no `language` (or
    # passes "auto"), VoxHub probes the first 30s with a small Whisper model
    # and forwards the detected ISO code to the active backend. Whisper,
    # Voxtral and Cohere backends are skipped (they detect internally).
    auto_detect_language: bool = Field(
        default=True,
        description="Auto-detect spoken language for backends that need a hint",
    )
    lang_detect_model: str = Field(
        default="openai/whisper-base",
        description="HF model id used for language probing (base is more accurate than tiny with minimal overhead)",
    )

    # Embedding security
    # Voice embeddings are biometric data. By default, cleartext HTTP is allowed
    # because VoxHub typically runs inside a Docker network (traffic never leaves
    # the host). Set to false if VoxHub is exposed on a public or untrusted network.
    allow_insecure_embeddings: bool = Field(
        default=True,
        description="Allow embedding extraction/return over plain HTTP. "
                    "Safe when VoxHub is only reachable within a Docker network. "
                    "Set to false if exposed publicly."
    )

def get_config() -> ServerConfig:
    return ServerConfig()
