import contextlib
import os
import threading
import time
import torch
import logging
import asyncio
import numpy as np
from typing import Dict, List, Optional, Any
from core.audio import load_audio, load_two_tracks
from core.registry import create_transcriber, list_supported_models, normalize_model_spec
from core.vad import UnifiedVAD
from core.segments import sanitize_segments, BoundaryRefiner
from core.lang_detect import WhisperLanguageDetector, validate_detected_language
from api.config import ServerConfig

logger = logging.getLogger(__name__)


class CancelledError(Exception):
    """Raised when a running job is cancelled."""


class TranscriptionService:
    def __init__(self, config: ServerConfig):
        self.config = config
        self._models: Dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(config.max_concurrent)
        # Dictation-style requests have a few slots of their own (see _slot)
        self._fast_slots = max(0, int(getattr(config, "fast_concurrent", 0)))
        self._fast_semaphore = asyncio.Semaphore(max(self._fast_slots, 1))
        self._vad_engines: Dict[str, UnifiedVAD] = {}
        self._boundary_refiner: Optional[BoundaryRefiner] = None
        self._lang_detector: Optional[WhisperLanguageDetector] = None
        self._aligner = None                 # core.align.ForcedAligner (wordalign)
        self._aligner_failed = False
        self._chunk_vad = None               # SileroVAD used for chunk boundaries
        # Silero keeps state between frames: the fast lane must not share the
        # instance a long recording is walking through, nor use its own from
        # two requests at once.
        self._fast_chunk_vad = None
        self._fast_vad_lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, asyncio.Event] = {}
        self._cleanup_task: Optional[asyncio.Task] = None
        # When work last went on: the idle clock of _idle_free_check
        self._last_activity = time.time()

    def _get_lang_detector(self) -> Optional[WhisperLanguageDetector]:
        """Lazy-construct the Whisper-based language detector."""
        if not getattr(self.config, "auto_detect_language", True):
            return None
        if self._lang_detector is None:
            self._lang_detector = WhisperLanguageDetector(
                model_id=getattr(self.config, "lang_detect_model", "openai/whisper-tiny"),
                device=str(self.config.device.value if hasattr(self.config.device, "value") else self.config.device),
            )
        return self._lang_detector

    def _get_boundary_refiner(self) -> Optional[BoundaryRefiner]:
        """Lazy-load the wav2vec2 boundary refiner."""
        if self._boundary_refiner is None:
            try:
                self._boundary_refiner = BoundaryRefiner(device=self.config.device)
            except Exception as e:
                logger.warning(f"Could not load BoundaryRefiner: {e}")
                return None
        return self._boundary_refiner

    def get_vad(self, mode: str) -> UnifiedVAD:
        if mode not in self._vad_engines:
            self._vad_engines[mode] = UnifiedVAD(
                mode=mode,
                hf_token=self.config.hf_token,
                silero_threshold=self.config.silero_threshold,
                override_threshold=self.config.override_threshold,
            )
        return self._vad_engines[mode]
        
    async def get_model(self, model_spec: str):
        async with self._lock:
            if model_spec not in self._models:
                logger.info(f"Loading model: {model_spec}")
                # Transcriber.load() is blocking, run in thread
                model_kwargs = {}
                if "voxtral" in model_spec:
                    model_kwargs = {
                        "precision": self.config.precision,
                        "flash_attn": self.config.flash_attn,
                        "compile_model": self.config.compile_model
                    }
                
                transcriber = await asyncio.to_thread(
                    create_transcriber,
                    model_spec,
                    device=self.config.device,
                    **model_kwargs
                )
                await asyncio.to_thread(transcriber.load)
                self._models[model_spec] = transcriber
            return self._models[model_spec]

    async def unload_model(self, model_spec: str) -> bool:
        async with self._lock:
            if model_spec in self._models:
                logger.info(f"Unloading model: {model_spec}")
                del self._models[model_spec]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return True
            return False

    def is_busy(self) -> bool:
        """True while a transcription runs (sync request or background job)."""
        if self._semaphore._value < self.config.max_concurrent:
            return True
        if self._fast_semaphore._value < max(self._fast_slots, 1):
            return True
        return any(j["status"] in ("pending", "processing") for j in self._jobs.values())

    async def free_resources(self, unload_models: bool = False) -> Dict[str, Any]:
        """Release the auxiliary models (pyannote VAD/diarization, forced aligner,
        language detector, boundary refiner, speaker-embedding model) and empty the
        CUDA cache. They reload lazily on the next request. With ``unload_models``
        the loaded transcribers are dropped too.

        Raises RuntimeError if a transcription is running.
        """
        import gc
        async with self._lock:
            if self.is_busy():
                raise RuntimeError("a transcription is running")
            freed = []
            if self._vad_engines:
                freed.append("vad/pyannote")
            self._vad_engines.clear()
            for attr, name in (("_boundary_refiner", "boundary_refiner"),
                               ("_lang_detector", "lang_detector"),
                               ("_aligner", "aligner"),
                               ("_chunk_vad", "chunk_vad"),
                               ("_fast_chunk_vad", "fast_chunk_vad")):
                if getattr(self, attr) is not None:
                    freed.append(name)
                setattr(self, attr, None)
            self._aligner_failed = False
            if unload_models and self._models:
                freed.extend(f"model:{m}" for m in self._models)
                self._models.clear()
            try:
                from core import embeddings
                if embeddings._backend is not None or embeddings._pipeline_embedding is not None:
                    freed.append("speaker_embedding")
                embeddings._backend = None
                embeddings._pipeline_embedding = None
                embeddings._pipeline_embedding_label = None
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not release embedding model: %s", e)
            before = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            after = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
            logger.info("Freed resources: %s (CUDA reserved %.2f -> %.2f GiB)",
                        freed, before / 2**30, after / 2**30)
            return {"freed": freed,
                    "cuda_reserved_gib_before": round(before / 2**30, 2),
                    "cuda_reserved_gib_after": round(after / 2**30, 2)}

    def list_loaded_models(self) -> List[str]:
        return list(self._models.keys())

    # ------------------------------------------------------------------
    # TTL cleanup
    # ------------------------------------------------------------------

    def start_cleanup_loop(self):
        """Start the background task that purges expired jobs. Call once at startup."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.ensure_future(self._ttl_cleanup_loop())

    async def _ttl_cleanup_loop(self):
        """Periodically remove finished jobs older than result_ttl."""
        while True:
            await asyncio.sleep(60)  # check every minute
            self._purge_expired_jobs()
            await self._idle_free_check()

    @contextlib.asynccontextmanager
    async def _working(self, slot: asyncio.Semaphore):
        """Hold a transcription slot and note when work last went on.

        The idle clock used to restart only when the once-a-minute check
        happened to fall during a request: short requests never did, so the
        aligner and Silero were dropped and reloaded (about 1.5 s) while
        requests kept coming."""
        async with slot:
            self._last_activity = time.time()
            try:
                yield
            finally:
                self._last_activity = time.time()

    async def _idle_free_check(self):
        """Free auxiliary models after VOXHUB_IDLE_FREE_SECONDS without activity (0 = off)."""
        idle = getattr(self.config, "idle_free_seconds", 0)
        if idle <= 0:
            return
        if self.is_busy():
            self._last_activity = time.time()
            return
        last = self._last_activity
        has_aux = bool(self._vad_engines or self._aligner or self._lang_detector or self._boundary_refiner)
        if has_aux and time.time() - last >= idle:
            try:
                await self.free_resources()
            except RuntimeError:
                pass
            self._last_activity = time.time()

    def _purge_expired_jobs(self):
        ttl = self.config.result_ttl
        if ttl <= 0:
            return  # 0 means keep forever
        now = time.time()
        expired = [
            jid for jid, job in self._jobs.items()
            if job["status"] in ("completed", "failed", "cancelled")
            and job.get("completed_at") is not None
            and (now - job["completed_at"]) > ttl
        ]
        for jid in expired:
            logger.info(f"Purging expired job {jid} (TTL {ttl}s exceeded)")
            self._jobs.pop(jid, None)
            self._cancel_flags.pop(jid, None)

    # ------------------------------------------------------------------
    # Job CRUD
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def list_jobs(self, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all jobs (without result payload), optionally filtered by status.
        Jobs are sorted by created_at descending (newest first)."""
        jobs = []
        for job in self._jobs.values():
            if status_filter and job["status"] != status_filter:
                continue
            jobs.append({k: v for k, v in job.items() if k != "result"})
        jobs.sort(key=lambda j: j["created_at"], reverse=True)
        return jobs

    def create_job(self, job_id: str, return_speaker_embeddings: bool = False):
        self._cancel_flags[job_id] = asyncio.Event()
        self._jobs[job_id] = {
            "id": job_id,
            "status": "pending",
            "stage": None,          # "loading", "detecting_language", "vad", "diarizing", "transcribing", "aligning", "embeddings", None when done
            "progress": 0,
            "chunks_done": None,    # wordalign only: transcription sub-progress
            "chunks_total": None,
            "created_at": time.time(),
            "updated_at": time.time(),   # bumped on every status change and by heartbeats (liveness signal for pollers)
            "completed_at": None,
            "result": None,
            "error": None,
            "return_speaker_embeddings": return_speaker_embeddings,
        }

    def cancel_job(self, job_id: str) -> bool:
        """Request cancellation for a running or pending job.
        Returns True if the cancellation was accepted."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job["status"] in ("completed", "failed", "cancelled"):
            return False  # already terminal
        # Signal the flag so the transcription loop can check it
        flag = self._cancel_flags.get(job_id)
        if flag:
            flag.set()
        # If still pending (not yet picked up), mark immediately
        if job["status"] == "pending":
            self._update_job(job_id, status="cancelled", completed_at=time.time(), result=None)
        return True

    def delete_job(self, job_id: str) -> bool:
        """Remove a finished job from memory. Running jobs must be cancelled first."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job["status"] in ("pending", "processing"):
            return False  # must cancel first
        self._jobs.pop(job_id, None)
        self._cancel_flags.pop(job_id, None)
        return True

    def _is_cancelled(self, job_id: str) -> bool:
        flag = self._cancel_flags.get(job_id)
        return flag is not None and flag.is_set()

    def _update_job(self, job_id: str, **kwargs):
        if job_id in self._jobs:
            kwargs.setdefault("updated_at", time.time())
            self._jobs[job_id].update(kwargs)

    async def _await_with_heartbeat(self, future: "asyncio.Future", job_id: Optional[str],
                                    stage: str, ceiling: float,
                                    interval: float = 5.0, bump: float = 0.1):
        """Await *future* while keeping the job visibly alive.

        Long CPU/GPU phases (Silero over a whole file, pyannote) report no
        internal progress, so polling consumers such as OpenHiNotes would see a
        frozen job and kill it as stale (5 min there). Every *interval* seconds
        this touches ``updated_at`` and nudges ``progress`` by *bump* up to
        *ceiling* — enough to prove liveness without lying about real progress.
        """
        while not future.done():
            try:
                await asyncio.wait_for(asyncio.shield(future), timeout=interval)
            except asyncio.TimeoutError:
                pass
            if not future.done() and job_id:
                cur = self._jobs.get(job_id, {}).get("progress", 0)
                self._job_progress(job_id, min(cur + bump, ceiling), stage=stage)
        return future.result()

    # ── Pipeline progress ranges ────────────────────────────────────
    # Each pipeline phase occupies a fixed slice of the 0–100 progress
    # bar.  Frequent updates within each phase keep the stale-job timer
    # in polling consumers (OpenHiNotes) happy and give users meaningful
    # feedback about what is happening.
    _PROG_LOADING      = (0,  5)    # audio load
    _PROG_LANG_DETECT  = (5,  8)    # language detection
    # legacy pipeline
    _PROG_VAD          = (8, 45)    # VAD + diarization
    _PROG_SANITIZE     = (45, 48)   # segment sanitisation / boundary refinement
    _PROG_MODEL_LOAD   = (48, 51)   # transcription model load
    _PROG_TRANSCRIBE   = (52, 95)   # segment-by-segment transcription
    # wordalign pipeline (transcription and diarization run concurrently)
    _PROG_WA_CHUNK      = (8, 10)   # Silero chunking
    _PROG_WA_TRANSCRIBE = (10, 60)  # chunk transcription (∥ diarization)
    _PROG_WA_DIARIZE    = (60, 70)  # waiting for diarization to finish
    _PROG_WA_ALIGN      = (70, 92)  # CTC alignment + speaker assignment
    _PROG_EMBEDDINGS   = (95, 100)  # speaker embedding extraction
    # NOTE: the 1-point gap between MODEL_LOAD end (51) and TRANSCRIBE
    # start (52) is intentional — it guarantees a progress change when
    # entering the transcription loop, which resets the stale-job timer
    # in polling consumers.

    _NATIVE_LID_PREFIXES = ("whisper:", "voxtral:", "cohere:")

    def _job_progress(self, job_id: Optional[str], progress: float,
                      stage: Optional[str] = None, **extra):
        """Convenience helper: update job progress (and optionally stage)."""
        if not job_id:
            return
        kwargs: Dict[str, Any] = {"progress": round(progress, 1)}
        if stage is not None:
            kwargs["stage"] = stage
        kwargs.update(extra)
        self._update_job(job_id, **kwargs)

    @staticmethod
    def _lerp(rng: tuple, frac: float) -> float:
        """Linearly interpolate within a (lo, hi) progress range."""
        lo, hi = rng
        return lo + (hi - lo) * max(0.0, min(1.0, frac))

    def _check_cancelled(self, job_id: Optional[str], where: str):
        if job_id and self._is_cancelled(job_id):
            raise CancelledError(f"Job {job_id} cancelled {where}")

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _get_aligner(self):
        """Lazy-load the CTC forced aligner (wordalign pipeline)."""
        if self._aligner is None and not self._aligner_failed:
            try:
                from core.align import ForcedAligner
                device = self.config.device.value if hasattr(self.config.device, "value") else str(self.config.device)
                if device in ("auto", "rocm"):
                    device = "auto"
                self._aligner = ForcedAligner(model=self.config.align_model, device=device)
            except Exception as e:
                self._aligner_failed = True
                logger.error(
                    "Could not load the forced aligner (%s): %s. "
                    "Falling back to the legacy pipeline for this process.",
                    self.config.align_model, e,
                )
        return self._aligner

    def _new_chunk_vad(self):
        from core.vad import SileroVAD
        return SileroVAD(
            threshold=self.config.chunk_silero_threshold,
            min_speech_duration_ms=200,
            min_silence_duration_ms=300,
        )

    def _get_chunk_vad(self):
        """Silero instance used for silence-bounded chunking (wordalign)."""
        if self._chunk_vad is None:
            self._chunk_vad = self._new_chunk_vad()
        return self._chunk_vad

    @staticmethod
    def _timed(queued: float, fn, *args):
        """Run ``fn`` in this worker thread. Returns its result, how long the
        call waited for the thread, and the CPU time the thread spent on it:
        a wall time well above that CPU time means the thread was kept
        waiting rather than computing."""
        waited = time.monotonic() - queued
        cpu = time.thread_time()
        return fn(*args), waited, time.thread_time() - cpu

    @staticmethod
    def _transcribe_backend_segment(transcriber, audio, language, context, transcript_mode):
        """Call a backend without imposing Cohere-only options on the others."""
        kwargs = {"language": language, "context": context}
        if getattr(transcriber, "supports_transcript_mode", False):
            kwargs["transcript_mode"] = transcript_mode
        return transcriber.transcribe_segment(audio, **kwargs)

    @classmethod
    def _transcribe_backend_words(cls, transcriber, audio, language, context, transcript_mode, native):
        """``(text, words)``; ``words`` is None when they still need aligning,
        which is always the case of a backend without word times."""
        # Read again for every chunk: a backend turns it off when its server
        # refuses the option.
        if not (native and getattr(transcriber, "supports_word_timestamps", False)):
            return cls._transcribe_backend_segment(
                transcriber, audio, language, context, transcript_mode
            ), None
        kwargs = {"language": language, "context": context}
        if getattr(transcriber, "supports_transcript_mode", False):
            kwargs["transcript_mode"] = transcript_mode
        return transcriber.transcribe_segment_words(audio, **kwargs)

    def _fast_speech_regions(self, audio, sampling_rate: int):
        """Speech regions for a fast-lane request, on that lane's own Silero
        instance, one request at a time (a dictation takes it about 10 ms
        per second of audio)."""
        with self._fast_vad_lock:
            if self._fast_chunk_vad is None:
                self._fast_chunk_vad = self._new_chunk_vad()
            return self._fast_chunk_vad.detect(audio, sampling_rate)

    def _slot(self, model_spec: str, pipeline: str, skip_align: bool):
        """Which queue a request waits in: ``(semaphore, is_fast)``.

        A dictation (``align=false`` without diarization, wordalign pipeline)
        needs no GPU work in this process: Silero runs on the CPU and the ASR
        model lives in a remote server that batches concurrent requests. Such
        a request gets a slot of its own instead of waiting for the recording
        being transcribed. Everything else, and any request whose backend runs
        in this process or is not loaded yet, waits in the main queue.
        """
        model = self._models.get(model_spec)
        if (
            self._fast_slots > 0
            and skip_align
            and pipeline == "wordalign"
            and model is not None
            and getattr(model, "is_remote", False)
        ):
            return self._fast_semaphore, True
        return self._semaphore, False

    async def _detect_language(self, audio, model_spec: str, language: Optional[str],
                               request_id: str, job_id: Optional[str],
                               probe: bool = True) -> tuple:
        """Return (language_hint_for_backend, detected_language_for_response).

        Backends with native LID (whisper, voxtral, cohere) never receive a hint we
        derived from the probe — they are better at it than whisper-base —
        but we still report the detected code in the response so consumers
        get a real ``language`` field instead of "unknown". ``probe=False``
        skips that informational probe for those backends.
        """
        normalized = (language or "").strip().lower()
        if normalized not in ("", "auto"):
            return normalized, normalized
        if not probe and model_spec.startswith(self._NATIVE_LID_PREFIXES):
            # The probe would only fill the response's ``language`` field
            # (these backends detect the language themselves): the fast path
            # (align=false) does without it.
            return None, None

        detector = self._get_lang_detector()
        if detector is None:
            return None, None
        self._job_progress(job_id, self._PROG_LANG_DETECT[0], stage="detecting_language")
        try:
            detected = await asyncio.to_thread(detector.detect, audio)
        except Exception as e:
            logger.warning(f"[{request_id}] Language detection failed: {e}")
            return None, None
        if not detected:
            logger.info(f"[{request_id}] Language detection inconclusive; proceeding without hint")
            return None, None

        if model_spec.startswith(self._NATIVE_LID_PREFIXES):
            logger.info(f"[{request_id}] Detected language {detected} (native-LID backend, hint not forwarded)")
            return None, detected
        validated = validate_detected_language(detected, model_spec)
        if validated:
            logger.info(f"[{request_id}] Auto-detected language: {detected}")
            return validated, detected
        logger.info(
            f"[{request_id}] Detected '{detected}' not supported by {model_spec}; "
            f"proceeding without language hint"
        )
        return None, detected

    async def _run_diarization(self, audio, vad_mode: str, diarize: bool, request_id: str,
                               job_id: Optional[str], prog_range: tuple,
                               speaker_hints: Dict[str, Any]) -> List[Dict]:
        """Run the VAD/diarization engine in a thread with a keepalive heartbeat.

        Returns the raw segment list (with ``speaker`` when diarize=True).
        """
        vad_engine = self.get_vad(vad_mode)

        def _vad_progress(stage_name: str, frac: float):
            self._job_progress(job_id, self._lerp(prog_range, frac), stage=stage_name)

        vad_future = asyncio.ensure_future(
            asyncio.to_thread(
                vad_engine.detect,
                audio,
                diarize=diarize,
                on_progress=_vad_progress,
                **speaker_hints,
            )
        )

        # The pyannote community pipeline doesn't report internal step
        # progress, so the bar would otherwise freeze for the entire
        # diarization: keep the job alive with the shared heartbeat.
        return await self._await_with_heartbeat(
            vad_future, job_id,
            stage="diarizing" if diarize else "vad",
            ceiling=prog_range[1] - 1,
        )

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    async def transcribe(
        self,
        audio_path: str,
        model_spec: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        vad_mode: Optional[str] = None,
        diarize: Optional[bool] = None,
        request_id: str = "",
        job_id: Optional[str] = None,
        return_speaker_embeddings: bool = False,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        pipeline: Optional[str] = None,
        context_bias: Optional[List[str]] = None,
        align: Optional[bool] = None,
        transcript_mode: Optional[str] = None,
        word_timing: Optional[str] = None,
        tracks: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe *audio_path* and return a result dict::

            {
              "segments": [{id, start, end, speaker, text, confidence?, words?}, ...],
              "language": "fr" | None,
              "duration": 1234.5,          # real audio duration in seconds
              "pipeline": "wordalign" | "legacy",
              "warnings": [...],
              "word_timing": "native" | "ctc" | "mixed",  # wordalign: what timed the words
              "untranscribed": [{start, end, reason}, ...],  # speech without text, when any
              "speaker_tracks": {"SPEAKER_00": "mic" | "others", ...},  # two-track recordings
              "speaker_embeddings": {...}, # only when requested
              "speaker_embedding_model": {"id": ..., "dim": ...},
              "timings": {"queue": 0.0, "transcribe": 1.2, ..., "total": 1.6},  # seconds per stage
            }

        ``align=False`` is the fast path for dictation (wordalign pipeline,
        diarization off): forced alignment is skipped, so word and segment
        times are spread evenly inside each chunk, and the informational
        language probe is skipped for backends that detect the language
        themselves. With ``diarize=True`` it is ignored (with a warning):
        attributing words to speakers needs real word times.

        ``tracks="mic_others"`` says that a two-channel file holds the
        microphone and what the computer played (see core.tracks): each is
        diarized on its own. A file with one channel is treated as usual.
        """
        model_spec = normalize_model_spec(model_spec or self.config.model)
        vad_mode = str(vad_mode or (self.config.vad.value if hasattr(self.config.vad, "value") else self.config.vad))
        diarize = diarize if diarize is not None else self.config.diarize
        pipeline = str(pipeline or (self.config.pipeline.value if hasattr(self.config.pipeline, "value") else self.config.pipeline))
        speaker_hints = {
            k: v for k, v in (
                ("num_speakers", num_speakers),
                ("min_speakers", min_speakers),
                ("max_speakers", max_speakers),
            ) if v is not None
        }
        warnings: List[str] = []
        skip_align = align is False
        if skip_align and diarize:
            warnings.append("align=false ignored: diarization needs word timestamps")
            skip_align = False
        # Seconds per stage, returned as ``timings``. ``queue`` is the wait
        # for a free slot (another transcription running).
        timings: Dict[str, float] = {}
        t_request = time.monotonic()
        slot, fast = self._slot(model_spec, pipeline, skip_align)

        async with self._working(slot):
            timings["queue"] = time.monotonic() - t_request
            # ── 1. Load audio ─────────────────────────────────────────
            self._check_cancelled(job_id, "before loading")
            self._job_progress(job_id, self._PROG_LOADING[0], stage="loading")
            logger.info(f"[{request_id}] Loading audio: {audio_path}")
            t_stage = time.monotonic()
            audio = await asyncio.to_thread(load_audio, audio_path)
            two_tracks = None
            if tracks == "mic_others" and diarize and pipeline == "wordalign":
                two_tracks = await asyncio.to_thread(load_two_tracks, audio_path)
            timings["load_audio"] = time.monotonic() - t_stage
            duration = len(audio) / 16000.0
            self._job_progress(job_id, self._PROG_LOADING[1])

            # ── 1a. Fail fast on the ASR backend ──────────────────────
            # For remote backends (vLLM) this is a cheap /models probe; for
            # in-process models it loads the weights, which we need anyway.
            # Doing it here means an unreachable vllm service is reported in
            # ~1 s instead of after language detection, aligner load and
            # chunking (~30-60 s on a cold start).
            self._job_progress(job_id, self._PROG_LOADING[1], stage="loading_model")
            t_stage = time.monotonic()
            asr_model = await self.get_model(model_spec)
            timings["model"] = time.monotonic() - t_stage
            context_bias = [t.strip() for t in (context_bias or []) if t and t.strip()]
            if context_bias and not getattr(asr_model, "supports_context_bias", False):
                # Accepted so clients can send it unconditionally; wiring it
                # into decoding is the job of the first backend that sets
                # supports_context_bias.
                logger.info(
                    f"[{request_id}] context_bias ({len(context_bias)} terms) ignored: "
                    f"{model_spec} does not support it"
                )
                warnings.append(f"context_bias ignored: {model_spec} does not support biasing")
            if transcript_mode and not getattr(asr_model, "supports_transcript_mode", False):
                logger.info(
                    f"[{request_id}] transcript_mode={transcript_mode} ignored: "
                    f"{model_spec} does not support it"
                )
                warnings.append(
                    f"transcript_mode ignored: {model_spec} does not support verbatim/clean modes"
                )

            # ── 1b. Language detection ────────────────────────────────
            t_stage = time.monotonic()
            lang_hint, detected_language = await self._detect_language(
                audio, model_spec, language, request_id, job_id, probe=not skip_align
            )
            timings["language"] = time.monotonic() - t_stage
            self._job_progress(job_id, self._PROG_LANG_DETECT[1])

            # ── 2-4. Pipeline ─────────────────────────────────────────
            # Aligner load (~1.2 GB for MMS_FA on first use) happens off the loop.
            # The fast path never touches the aligner, so it neither waits for
            # that load nor falls back to legacy when the aligner is missing.
            # Neither does a backend that times its words: the aligner is then
            # loaded later, and only if a chunk needs it.
            can_time = getattr(asr_model, "supports_word_timestamps", False)
            native_words = (
                pipeline == "wordalign" and not skip_align and can_time
                and (word_timing or ("native" if self.config.native_word_times else "ctc")) == "native"
            )
            if word_timing == "native" and not can_time:
                warnings.append(f"word_timing=native ignored: {model_spec} gives no word times")
            t_stage = time.monotonic()
            aligner_missing = (
                pipeline == "wordalign" and not skip_align and not native_words
                and await asyncio.to_thread(self._get_aligner) is None
            )
            timings["aligner_load"] = time.monotonic() - t_stage
            if aligner_missing:
                warnings.append(
                    f"forced aligner '{self.config.align_model}' unavailable; "
                    "fell back to the legacy pipeline"
                )
                pipeline = "legacy"

            diagnostics: Dict[str, Any] = {}
            t_pipeline = time.monotonic()
            if pipeline == "wordalign":
                final_data = await self._run_wordalign(
                    audio, model_spec, lang_hint, prompt, diarize,
                    request_id, job_id, speaker_hints, warnings, diagnostics,
                    align=not skip_align, timings=timings, fast=fast,
                    transcript_mode=transcript_mode, native_words=native_words,
                    two_tracks=two_tracks,
                )
            else:
                if diarize and vad_mode == "silero":
                    warnings.append(
                        "diarize=true with vad_mode=silero: Silero has no speaker "
                        "labels, every segment is SPEAKER_00. Use vad_mode=pyannote "
                        "or hybrid (or the wordalign pipeline) for diarization."
                    )
                final_data = await self._run_legacy(
                    audio, model_spec, lang_hint, prompt, vad_mode, diarize,
                    request_id, job_id, speaker_hints, diagnostics,
                    transcript_mode=transcript_mode,
                )
                timings["pipeline"] = time.monotonic() - t_pipeline

            result: Dict[str, Any] = {
                "segments": final_data,
                "language": detected_language,
                "duration": round(duration, 3),
                "pipeline": pipeline,
                "warnings": warnings,
            }
            if getattr(asr_model, "supports_transcript_mode", False):
                result["transcript_mode"] = transcript_mode or getattr(
                    asr_model, "transcript_mode", "verbatim"
                )
            for key in ("word_timing", "untranscribed", "speaker_tracks"):
                if diagnostics.get(key):
                    result[key] = diagnostics[key]
            if diagnostics.get("turns"):
                # Raw diarization turns (pyannote, before any per-pipeline
                # processing). verbose_json exposes them as ``diarization``.
                for key, source in (("diarization", "turns"), ("diarization_exclusive", "exclusive_turns")):
                    if not diagnostics.get(source):
                        continue
                    result[key] = [
                        {
                            "start": round(float(t["start"]), 3),
                            "end": round(float(t["end"]), 3),
                            "speaker": t.get("speaker", "SPEAKER_00"),
                        }
                        for t in diagnostics[source]
                        if float(t["end"]) > float(t["start"])
                    ]
                if diagnostics.get("merges"):
                    result["diarization_merges"] = diagnostics["merges"]
                if diagnostics.get("distances"):
                    result["diarization_distances"] = {
                        a: {b: round(d, 3) for b, d in row.items()}
                        for a, row in diagnostics["distances"].items()
                    }

            # ── 5. Speaker embeddings ─────────────────────────────────
            if return_speaker_embeddings and diarize and final_data:
                self._job_progress(job_id, self._PROG_EMBEDDINGS[0], stage="embeddings")
                t_stage = time.monotonic()
                try:
                    from core.embeddings import extract_per_speaker_embeddings, embedding_model_info
                    logger.info(f"[{request_id}] Extracting per-speaker embeddings ({self.config.embedding_model})")
                    # Two tracks: each voice from the channel it is on
                    side = dict(zip(("mic", "others"), two_tracks or ()))
                    result["speaker_embeddings"] = await asyncio.to_thread(
                        extract_per_speaker_embeddings,
                        audio,
                        final_data,
                        16000,
                        self.config.hf_token,
                        self.config.embedding_model,
                        {label: side[track] for label, track in result.get("speaker_tracks", {}).items()},
                    )
                    result["speaker_embedding_model"] = embedding_model_info(self.config.embedding_model)
                except Exception as e:
                    logger.warning(f"[{request_id}] Speaker embedding extraction failed: {e}")
                    warnings.append(f"speaker embedding extraction failed: {e}")
                timings["embeddings"] = time.monotonic() - t_stage

            timings["total"] = time.monotonic() - t_request
            result["timings"] = {k: round(v, 3) for k, v in timings.items()}
            logger.info(
                f"[{request_id}] Done in {timings['total']:.2f}s for {duration:.1f}s of audio"
                f"{', fast lane' if fast else ''} ("
                + ", ".join(f"{k} {v:.2f}" for k, v in timings.items() if k != "total" and v >= 0.005)
                + ")"
            )

            if job_id:
                self._update_job(
                    job_id, status="completed", stage=None,
                    progress=100, result=result, completed_at=time.time(),
                )
            return result

    # ------------------------------------------------------------------
    # Pipeline A — legacy (diarize → transcribe each turn)
    # ------------------------------------------------------------------

    async def _merge_clusters(
        self, audio, turns: List[Dict], speaker_hints: Dict[str, Any],
        request_id: str, diagnostics: Optional[Dict[str, Any]],
    ) -> List[Dict]:
        """Fold pyannote clusters that are the same voice (see core.speaker_merge).

        Runs off the event loop (one pyannote/embedding pass per cluster,
        capped at 60 s of audio each). Failures never break a transcription:
        the raw turns are kept and the error is logged.
        """
        threshold = self.config.speaker_merge_threshold
        if len({t.get("speaker") for t in turns}) < 2:
            return turns
        if threshold <= 0 and not self.config.speaker_distances:
            return turns
        floor = speaker_hints.get("num_speakers") or speaker_hints.get("min_speakers")
        try:
            from core.speaker_merge import merge_speaker_clusters
            out = await asyncio.to_thread(
                merge_speaker_clusters, audio, turns, threshold, 16000, floor, self.config.hf_token,
                self.config.embedding_model, self.config.speaker_same_voice_threshold,
            )
        except Exception as e:
            logger.warning(f"[{request_id}] Speaker cluster merge skipped: {e}")
            return turns
        if diagnostics is not None:
            diagnostics["merges"] = out["merges"]
            diagnostics["distances"] = out["distances"]
        if out["merges"]:
            logger.info(
                f"[{request_id}] Merged speaker clusters: "
                + ", ".join(f"{m['from']}→{m['into']} (d={m['distance']})" for m in out["merges"])
            )
        return out["turns"]

    def _diarize_two_tracks(self, two_tracks, speaker_hints: Dict[str, Any], should_stop) -> Dict[str, Any]:
        """Diarize the microphone, then what the computer played, and put the
        two together (see core.tracks). Runs in a worker thread.

        The microphone comes first: how many people it heard says how many of
        ``num_speakers`` are left for the other end. It gets no count itself,
        nobody told us how the total splits.
        """
        from core.speaker_merge import merge_speaker_clusters
        from core.tracks import combine, echo_speakers, likeness, remote_count

        engine = self.get_vad("pyannote")

        def one(audio, count: Optional[int] = None) -> List[Dict]:
            # A silent channel (nobody spoke on that side) is not worth a run
            if not len(audio) or float(np.max(np.abs(audio))) < 1e-3:
                return []
            hints = {"num_speakers": count} if count else {}
            turns = engine.detect(audio, diarize=True, should_stop=should_stop, **hints)
            if self.config.speaker_merge_threshold > 0 and len({t["speaker"] for t in turns}) > 1:
                try:
                    turns = merge_speaker_clusters(
                        audio, turns, self.config.speaker_merge_threshold, 16000, count, self.config.hf_token,
                        self.config.embedding_model, self.config.speaker_same_voice_threshold,
                    )["turns"]
                except Exception as e:  # noqa: BLE001 - as for the other recordings, keep the raw turns
                    logger.warning(f"Speaker cluster merge skipped: {e}")
            return turns

        mic, others = two_tracks
        mic_turns = one(mic)
        total = speaker_hints.get("num_speakers")
        local = len({t["speaker"] for t in mic_turns})
        other_turns = one(others, remote_count(total, local))
        echoes = echo_speakers(mic_turns, other_turns, lambda turns: likeness(mic, others, turns))
        if total and echoes:
            # Some of the voices counted as local were the loudspeakers
            count = remote_count(total, local - len(echoes))
            if count != remote_count(total, local):
                other_turns = one(others, count)
        return combine(mic_turns, other_turns, echoes)

    async def _run_legacy(
        self, audio, model_spec: str, language: Optional[str], prompt: Optional[str],
        vad_mode: str, diarize: bool, request_id: str, job_id: Optional[str],
        speaker_hints: Dict[str, Any],
        diagnostics: Optional[Dict[str, Any]] = None,
        transcript_mode: Optional[str] = None,
    ) -> List[Dict]:
        # ── 2. VAD / Diarization ──────────────────────────────────────
        self._check_cancelled(job_id, "before VAD")
        self._job_progress(job_id, self._PROG_VAD[0], stage="vad")
        logger.info(f"[{request_id}] Running VAD ({vad_mode}, diarize={diarize})")
        segments = await self._run_diarization(
            audio, vad_mode, diarize, request_id, job_id, self._PROG_VAD, speaker_hints
        )
        if diarize and len(segments) > 1:
            segments = await self._merge_clusters(audio, segments, speaker_hints, request_id, diagnostics)
        if diagnostics is not None and diarize:
            # Turns after cluster merging but before the sanitizer trims
            # overlaps and absorbs micro-turns: what the wordalign pipeline sees.
            diagnostics["turns"] = [dict(s) for s in segments]

        # 2b. Sanitize segments (overlap resolution, micro-turn absorption)
        self._job_progress(job_id, self._PROG_SANITIZE[0])
        if len(segments) > 1:
            segments = await asyncio.to_thread(
                sanitize_segments, segments,
                min_turn_duration=self.config.min_turn_duration,
            )
            logger.info(f"[{request_id}] {len(segments)} segments after sanitization")

        # 2c. Optional wav2vec2 boundary refinement
        if self.config.refine_boundaries:
            refiner = self._get_boundary_refiner()
            if refiner:
                segments = await asyncio.to_thread(refiner.refine_boundaries, audio, segments)
                logger.info(f"[{request_id}] Boundaries refined with wav2vec2")
        self._job_progress(job_id, self._PROG_SANITIZE[1])

        # ── 3. Load transcription model ───────────────────────────────
        self._check_cancelled(job_id, "before transcription")
        self._job_progress(job_id, self._PROG_MODEL_LOAD[0], stage="transcribing")
        transcriber = await self.get_model(model_spec)
        self._job_progress(job_id, self._PROG_MODEL_LOAD[1], stage="transcribing")

        # ── 4. Transcribe segments ────────────────────────────────────
        logger.info(f"[{request_id}] Transcribing {len(segments)} segments with {model_spec}")
        final_data: List[Dict] = []
        current_context = prompt  # Initial prompt from user
        sampling_rate = 16000
        n_segs = max(len(segments), 1)

        for i, seg in enumerate(segments):
            self._check_cancelled(job_id, f"during transcription (segment {i}/{len(segments)})")

            # Report the START of this segment's slice so the bar reflects
            # "working on segment i" rather than jumping ahead. Critical for
            # single-segment jobs where the only inference call can take minutes.
            self._job_progress(job_id, self._lerp(self._PROG_TRANSCRIBE, i / n_segs))

            start_samp = int(seg["start"] * sampling_rate)
            end_samp = int(seg["end"] * sampling_rate)
            seg_duration = seg["end"] - seg["start"]

            # Drop segments shorter than the configured floor. Below ~0.5s the
            # ASR backend has too little signal to override its language-prior
            # fallback and tends to emit hallucinated boilerplate.
            if seg_duration < self.config.min_segment_duration:
                logger.debug(
                    f"[{request_id}] Skipping short segment "
                    f"[{seg['start']:.2f}-{seg['end']:.2f}s] "
                    f"({seg_duration*1000:.0f}ms < "
                    f"{self.config.min_segment_duration*1000:.0f}ms)"
                )
                continue

            segment_audio = audio[start_samp:end_samp]

            # Energy gate: VAD answers "is there speech somewhere in this
            # window", not "is the SNR high enough for ASR".
            if self.config.min_segment_rms > 0 and segment_audio.size > 0:
                rms = float(np.sqrt(np.mean(segment_audio.astype(np.float32) ** 2)))
                if rms < self.config.min_segment_rms:
                    logger.debug(
                        f"[{request_id}] Skipping low-energy segment "
                        f"[{seg['start']:.2f}-{seg['end']:.2f}s] "
                        f"rms={rms:.4f} < {self.config.min_segment_rms}"
                    )
                    continue

            speaker = seg.get("speaker", "SPEAKER_00")

            # Handle context carry for models that support it
            context = None
            if transcriber.supports_context_carry:
                if i == 0 and prompt:
                    context = prompt
                elif final_data and final_data[-1]["speaker"] == speaker:
                    context = current_context

            text = await asyncio.to_thread(
                self._transcribe_backend_segment,
                transcriber,
                segment_audio,
                language,
                context,
                transcript_mode,
            )

            if i % 5 == 0 or i == len(segments) - 1:
                logger.info(f"[{request_id}] Progress: {i+1}/{len(segments)} segments processed")
            self._job_progress(job_id, self._lerp(self._PROG_TRANSCRIBE, (i + 1) / n_segs))

            if not text or not text.strip():
                continue

            current_context = text

            # Merge if same speaker and small gap (0.8s)
            should_merge = (
                final_data
                and final_data[-1]["speaker"] == speaker
                and (seg["start"] - final_data[-1]["end"]) < 0.8
            )
            if should_merge:
                final_data[-1]["end"] = round(seg["end"], 3)
                final_data[-1]["text"] += " " + str(text)
            else:
                final_data.append({
                    "id": len(final_data),
                    "start": round(seg["start"], 3),
                    "end": round(seg["end"], 3),
                    "speaker": speaker,
                    "text": str(text),
                })
        return final_data

    # ------------------------------------------------------------------
    # Pipeline B — wordalign (transcribe chunks ∥ diarize → align → assign)
    # ------------------------------------------------------------------

    async def _run_wordalign(self, *args, **kwargs) -> List[Dict]:
        """Run pipeline B (see ``_wordalign``) and leave nothing behind.

        Diarization runs in a thread beside the transcription. When the
        request fails or is cancelled first, that thread used to go on: the
        slot was given to the next recording while pyannote was still using
        the GPU for this one. It is told to stop, and waited for, before the
        slot is released.
        """
        background: Dict[str, Any] = {}
        try:
            return await self._wordalign(*args, background=background, **kwargs)
        finally:
            task = background.get("diarization")
            if task is not None and not task.done():
                background["stop"].set()
                await asyncio.wait({task})
            if task is not None and task.done() and not task.cancelled():
                task.exception()  # read it, or asyncio reports it as lost

    async def _wordalign(
        self, audio, model_spec: str, language: Optional[str], prompt: Optional[str],
        diarize: bool, request_id: str, job_id: Optional[str],
        speaker_hints: Dict[str, Any], warnings: List[str],
        diagnostics: Optional[Dict[str, Any]] = None,
        align: bool = True,
        timings: Optional[Dict[str, float]] = None,
        fast: bool = False,
        transcript_mode: Optional[str] = None,
        native_words: bool = False,
        background: Optional[Dict[str, Any]] = None,
        two_tracks: Optional[tuple] = None,
    ) -> List[Dict]:
        """Run pipeline B. ``diagnostics``, when given, receives the raw pyannote
        ``turns`` so the caller can expose them (bench DER, offline tuning of
        the word→speaker rule). ``align=False`` skips forced alignment (word
        times spread evenly inside each chunk); ``timings`` receives the
        seconds spent in each stage; ``fast`` is a request running beside the
        main queue (see ``_slot``); ``native_words`` takes the word times from
        the ASR backend where it gives them; ``background`` receives the
        diarization task and the event that stops it."""
        from core.chunking import build_chunks, split_chunk
        from core.align import assign_word_speakers, words_to_segments, uniform_word_times, split_words
        from core.repetition import trim_tail_loop

        sampling_rate = 16000
        duration = len(audio) / sampling_rate

        # ── 2. Silence-bounded chunking (Silero, CPU, fast) ───────────
        self._check_cancelled(job_id, "before chunking")
        self._job_progress(job_id, self._PROG_WA_CHUNK[0], stage="vad")
        # Silero walks the whole file in 32 ms windows from Python: on a long
        # recording this is minutes of CPU with no intermediate progress, so
        # the poller must see a heartbeat or it declares the job stale.
        t_vad = time.monotonic()
        regions = self._fast_speech_regions if fast else self._get_chunk_vad().detect
        detect = asyncio.to_thread(self._timed, time.monotonic(), regions, audio, sampling_rate)
        speech, vad_wait, vad_cpu = await self._await_with_heartbeat(
            asyncio.ensure_future(detect),
            job_id, stage="vad", ceiling=self._PROG_WA_CHUNK[1] - 0.5,
        )
        vad_seconds = time.monotonic() - t_vad
        logger.info(
            f"[{request_id}] Silero chunking VAD: {len(speech)} speech regions "
            f"in {vad_seconds:.2f}s (waited {vad_wait:.2f}s for a thread, {vad_cpu:.2f}s of CPU) "
            f"for {duration:.0f}s of audio"
        )
        if timings is not None:
            timings["vad"] = vad_seconds
            timings["vad_wait"] = vad_wait
            timings["vad_cpu"] = vad_cpu
        chunks = build_chunks(
            speech, duration,
            target_duration=self.config.chunk_target_duration,
            max_duration=self.config.chunk_max_duration,
            min_duration=self.config.chunk_min_duration,
            edge_pad=self.config.chunk_edge_pad,
        )
        logger.info(
            f"[{request_id}] {len(speech)} speech regions → {len(chunks)} chunks "
            f"(target {self.config.chunk_target_duration:.0f}s, max {self.config.chunk_max_duration:.0f}s)"
        )
        self._job_progress(job_id, self._PROG_WA_CHUNK[1], chunks_total=len(chunks), chunks_done=0)
        if not chunks:
            logger.warning(f"[{request_id}] No speech detected")
            return []

        # ── 3. Diarization in the background ──────────────────────────
        # pyannote needs the *whole* file for consistent speaker labels, so
        # it runs once on the full audio, concurrently with transcription.
        diar_task = None
        diar_extras: Dict[str, Any] = {}
        if diarize:
            stop = threading.Event()
            if two_tracks is not None:
                detection = asyncio.to_thread(
                    self._diarize_two_tracks, two_tracks, speaker_hints, stop.is_set
                )
            else:
                detection = asyncio.to_thread(
                    self.get_vad("pyannote").detect,
                    audio, diarize=True, should_stop=stop.is_set, extras=diar_extras, **speaker_hints,
                )
            diar_task = asyncio.ensure_future(detection)
            if background is not None:
                background.update(diarization=diar_task, stop=stop)

        # ── 4. Transcribe chunks (concurrently for remote backends) ───
        self._check_cancelled(job_id, "before transcription")
        self._job_progress(job_id, self._PROG_WA_TRANSCRIBE[0], stage="transcribing")
        transcriber = await self.get_model(model_spec)
        is_remote = getattr(transcriber, "is_remote", "vllm" in model_spec)
        concurrency = self.config.transcribe_concurrency if is_remote else 1
        sem = asyncio.Semaphore(concurrency)

        texts: Dict[int, str] = {}          # chunk index → text
        native: Dict[int, Optional[List[Dict]]] = {}  # chunk index → words timed by the backend
        guard_loops = getattr(transcriber, "guard_tail_loops", False)

        # Speech that ends up without text. It used to vanish from the
        # transcript with nothing but a log line.
        lost: List[Dict] = []
        failure: Dict[str, Any] = {"speech": 0.0, "error": None, "abort": False}

        def _speech_in(start: float, end: float) -> float:
            return sum(max(0.0, min(end, r["end"]) - max(start, r["start"])) for r in speech)

        total_speech = max(_speech_in(0.0, duration), 1e-3)

        def _chunk_failed(chunk: Dict, error: Exception):
            """Go on without this chunk, unless too much would be missing."""
            seconds = _speech_in(chunk["start"], chunk["end"]) or (chunk["end"] - chunk["start"])
            failure["speech"] += seconds
            failure["error"] = failure["error"] or error
            if failure["speech"] > self.config.max_failed_fraction * total_speech:
                failure["abort"] = True
                raise error
            logger.error(
                f"[{request_id}] Chunk [{chunk['start']:.1f}-{chunk['end']:.1f}s] failed, "
                f"going on without it: {error}"
            )
            lost.append({"start": chunk["start"], "end": chunk["end"], "reason": "error"})

        done_count = [0]
        total = [len(chunks)]

        def _context_for(idx: int) -> Optional[str]:
            if not transcriber.supports_context_carry:
                return None
            if idx == 0:
                return prompt
            # Latest finished chunk before this one (may be idx-1 or earlier
            # when running concurrently); the user prompt is the fallback.
            for k in range(idx - 1, -1, -1):
                if texts.get(k):
                    return texts[k]
            return prompt

        async def _transcribe_chunk(chunk: Dict, depth: int = 0) -> tuple:
            """``(text, words)``, ``words`` in file time or None (to align)."""
            s = int(chunk["start"] * sampling_rate)
            e = int(chunk["end"] * sampling_rate)
            async with sem:
                # Check INSIDE the semaphore: gather() starts every chunk
                # coroutine at once, so a check before the slot is acquired
                # runs for all chunks at t=0 and a later cancel would never
                # stop the queued ones from hitting vLLM.
                self._check_cancelled(job_id, "during transcription")
                if failure["abort"]:
                    raise failure["error"]
                failed = False
                try:
                    text, words = await asyncio.to_thread(
                        self._transcribe_backend_words,
                        transcriber,
                        audio[s:e],
                        language,
                        _context_for(chunk["index"]),
                        transcript_mode,
                        native_words,
                    )
                except Exception as error:  # noqa: BLE001 - the backend already retried
                    _chunk_failed(chunk, error)
                    text, words, failed = "", [], True
            text = (text or "").strip()
            if words:
                words = [
                    {**w, "start": round(chunk["start"] + w["start"], 3), "end": round(chunk["start"] + w["end"], 3)}
                    for w in words
                ]
            chunk_len = chunk["end"] - chunk["start"]
            # A loop at the end of the output: what was said after it started
            # is missing, so the chunk is worth another try, like an empty one.
            before_loop = trim_tail_loop(text) if guard_loops else text
            looped = before_loop != text
            # An empty result on a long chunk is not silence (Silero put speech
            # there): it's a dropped hallucination loop or a timeout. Retry on
            # two halves instead of losing minutes of speech.
            if (
                (not text or looped) and not failed
                and chunk_len >= 2 * self.config.chunk_min_duration and depth < 2
            ):
                halves = split_chunk(chunk, speech, min_part=self.config.chunk_min_duration / 2)
                if len(halves) == 2:
                    logger.warning(
                        f"[{request_id}] {'Repetition loop in' if looped else 'Empty/dropped'} output for chunk "
                        f"[{chunk['start']:.1f}-{chunk['end']:.1f}s]; retrying on two halves"
                    )
                    total[0] += 1
                    # Both halves at once (the semaphore still bounds the
                    # load on vLLM): a chunk that timed out has already cost
                    # minutes, no reason to pay for the halves one by one.
                    parts = await asyncio.gather(
                        *(_transcribe_chunk(h, depth + 1) for h in halves)
                    )
                    text = " ".join(t for t, _ in parts if t).strip()
                    if not text and looped:
                        lost[:] = [x for x in lost if not chunk["start"] <= x["start"] < chunk["end"]]
                        return before_loop, None
                    timed = [w for t, w in parts if t]
                    return text, None if None in timed else [w for ws in timed for w in ws]
            if looped:
                text, words = before_loop, None
            if not text and not failed and _speech_in(chunk["start"], chunk["end"]) >= self._MIN_LOST_SPEECH:
                lost.append({"start": chunk["start"], "end": chunk["end"], "reason": "no_text"})
            done_count[0] += 1
            self._job_progress(
                job_id,
                self._lerp(self._PROG_WA_TRANSCRIBE, done_count[0] / max(total[0], 1)),
                chunks_done=done_count[0], chunks_total=total[0],
            )
            if done_count[0] % 5 == 0 or done_count[0] == total[0]:
                logger.info(f"[{request_id}] Progress: {done_count[0]}/{total[0]} chunks transcribed")
            return text, words

        async def _run(chunk: Dict):
            texts[chunk["index"]], native[chunk["index"]] = await _transcribe_chunk(chunk)

        # A chunk reports progress only when it completes, and a single
        # request can run for minutes: the vLLM timeout is 3x the chunk
        # duration (9 min for a 180 s chunk) and a hallucination loop on
        # trailing noise/silence uses all of it. Without a heartbeat the
        # poller sees a frozen job on the last chunk(s) and kills it as stale
        # (300 s in OpenHiNotes). bump=0: touch updated_at only, the progress
        # bar keeps following completed chunks.
        t_asr = time.monotonic()
        await self._await_with_heartbeat(
            asyncio.ensure_future(asyncio.gather(*(_run(c) for c in chunks))),
            job_id, stage="transcribing", ceiling=self._PROG_WA_TRANSCRIBE[1], bump=0.0,
        )
        if timings is not None:
            timings["transcribe"] = time.monotonic() - t_asr
        self._report_lost(lost, warnings, diagnostics)

        # ── 5. Wait for diarization ───────────────────────────────────
        turns: List[Dict] = []
        exclusive: List[Dict] = []
        t_diar = time.monotonic()
        if diar_task is not None:
            self._job_progress(job_id, self._PROG_WA_DIARIZE[0], stage="diarizing")
            while not diar_task.done():
                self._check_cancelled(job_id, "during diarization")
                try:
                    await asyncio.wait_for(asyncio.shield(diar_task), timeout=5)
                except asyncio.TimeoutError:
                    pass
                except Exception:  # noqa: BLE001 - handled with its result below
                    break
                if not diar_task.done() and job_id:
                    cur = self._jobs.get(job_id, {}).get("progress", 0)
                    self._job_progress(job_id, min(cur + 0.1, self._PROG_WA_DIARIZE[1] - 1), stage="diarizing")
            try:
                turns = diar_task.result()
            except Exception as e:
                logger.exception(f"[{request_id}] Diarization failed: {e}")
                warnings.append(f"diarization failed, single speaker assumed: {e}")
                turns = []
            if isinstance(turns, dict):  # two tracks, already merged within each
                if diagnostics is not None:
                    diagnostics["speaker_tracks"] = turns["tracks"]
                logger.info(
                    f"[{request_id}] Two tracks: {turns['tracks']}, {turns['echoes']} echo(es) of the "
                    "other end dropped from the microphone"
                )
                turns = turns["turns"]
            logger.info(f"[{request_id}] Diarization: {len(turns)} turns, "
                        f"{len({t.get('speaker') for t in turns})} speakers")
            merged: Dict[str, Any] = {}
            if two_tracks is None:
                turns = await self._merge_clusters(audio, turns, speaker_hints, request_id, merged)
            into = {m["from"]: m["into"] for m in merged.get("merges") or []}
            exclusive = [
                {**t, "speaker": into.get(t["speaker"], t["speaker"])}
                for t in (diar_extras.get("exclusive_turns") or [] if turns else [])
            ]
            if diagnostics is not None:
                diagnostics.update(merged)
            if timings is not None:
                # What was left to wait for once the chunks were transcribed
                # (diarization runs alongside transcription), plus the merge.
                timings["diarize"] = time.monotonic() - t_diar
        self._job_progress(job_id, self._PROG_WA_DIARIZE[1])

        # ── 6. Forced alignment → words ───────────────────────────────
        self._check_cancelled(job_id, "before alignment")
        self._job_progress(job_id, self._PROG_WA_ALIGN[0], stage="aligning")
        t_align = time.monotonic()
        # The backend's own word times where it gave them, the aligner for the
        # other chunks (all of them with a backend that times nothing).
        to_align = [c for c in chunks if texts.get(c["index"]) and native.get(c["index"]) is None]
        aligner = await asyncio.to_thread(self._get_aligner) if align and to_align else None
        if align and to_align and aligner is None:
            warnings.append(
                f"forced aligner '{self.config.align_model}' unavailable: word times and speakers "
                f"are approximate in {len(to_align)} of {len(chunks)} chunks"
            )
        if align and diagnostics is not None:
            n_native = sum(1 for c in chunks if texts.get(c["index"])) - len(to_align)
            if n_native or to_align:
                diagnostics["word_timing"] = "ctc" if not n_native else "mixed" if to_align else "native"
        words: List[Dict] = []
        n_chunks = len(chunks)
        for i, chunk in enumerate(chunks):
            text = texts.get(chunk["index"], "")
            if not text:
                continue
            s = int(chunk["start"] * sampling_rate)
            e = int(chunk["end"] * sampling_rate)
            if native.get(chunk["index"]) is not None:
                chunk_words = native[chunk["index"]]
            elif aligner is not None:
                chunk_words = await self._await_with_heartbeat(
                    asyncio.ensure_future(
                        asyncio.to_thread(aligner.align, audio[s:e], text, chunk["start"])
                    ),
                    job_id, stage="aligning", ceiling=self._PROG_WA_ALIGN[1], bump=0.0,
                )
            else:
                chunk_words = uniform_word_times(split_words(text), chunk["start"], chunk["end"])
            words.extend(chunk_words)
            self._job_progress(job_id, self._lerp(self._PROG_WA_ALIGN, 0.9 * (i + 1) / n_chunks))
        words.sort(key=lambda w: w["start"])
        if timings is not None:
            timings["align"] = time.monotonic() - t_align

        # ── 7. Word → speaker, words → segments ───────────────────────
        if diagnostics is not None:
            diagnostics["turns"] = turns
            diagnostics["exclusive_turns"] = exclusive
        words = assign_word_speakers(
            words, exclusive if self.config.exclusive_turns and exclusive else turns,
            max_gap=self.config.word_speaker_max_gap,
            min_overlap=self.config.word_speaker_min_overlap,
            ambiguity=self.config.word_speaker_ambiguity,
            continuity_window=self.config.word_speaker_continuity_window,
        )
        segments = words_to_segments(
            words,
            max_pause=self.config.segment_max_pause,
            max_duration=self.config.segment_max_duration,
        )
        self._job_progress(job_id, self._PROG_WA_ALIGN[1])
        logger.info(f"[{request_id}] wordalign: {len(words)} words → {len(segments)} segments")
        return segments

    # A second of noise taken for speech is not worth a warning
    _MIN_LOST_SPEECH = 3.0

    @staticmethod
    def _report_lost(lost: List[Dict], warnings: List[str], diagnostics: Optional[Dict[str, Any]]):
        """Tell the caller where speech was heard and no text came out."""
        spans: List[Dict] = []
        for item in sorted(lost, key=lambda x: x["start"]):
            if spans and item["reason"] == spans[-1]["reason"] and item["start"] - spans[-1]["end"] < 1.0:
                spans[-1]["end"] = max(spans[-1]["end"], item["end"])
            else:
                spans.append(dict(item))
        why = {"error": "the ASR backend failed", "no_text": "the ASR backend returned no text"}
        for span in spans:
            warnings.append(
                f"not transcribed: {span['start']:.1f}-{span['end']:.1f}s has speech but {why[span['reason']]}"
            )
        if spans and diagnostics is not None:
            diagnostics["untranscribed"] = spans

    async def transcribe_job_runner(
        self,
        job_id: str,
        audio_path: str,
        model_spec: Optional[str] = None,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        vad_mode: Optional[str] = None,
        diarize: Optional[bool] = None,
        request_id: str = "",
        return_speaker_embeddings: bool = False,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        pipeline: Optional[str] = None,
        context_bias: Optional[List[str]] = None,
        align: Optional[bool] = None,
        transcript_mode: Optional[str] = None,
        word_timing: Optional[str] = None,
        tracks: Optional[str] = None,
    ):
        try:
            # If cancelled while still pending, skip entirely
            if self._is_cancelled(job_id):
                self._update_job(job_id, status="cancelled", completed_at=time.time(), result=None)
                return
            self._update_job(job_id, status="processing")
            await self.transcribe(
                audio_path=audio_path,
                model_spec=model_spec,
                language=language,
                prompt=prompt,
                vad_mode=vad_mode,
                diarize=diarize,
                request_id=request_id,
                job_id=job_id,
                return_speaker_embeddings=return_speaker_embeddings,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                pipeline=pipeline,
                context_bias=context_bias,
                align=align,
                transcript_mode=transcript_mode,
                word_timing=word_timing,
                tracks=tracks,
            )
        except CancelledError:
            logger.info(f"[{request_id}] Job {job_id} cancelled")
            self._update_job(job_id, status="cancelled", completed_at=time.time(), result=None)
        except Exception as e:
            logger.exception(f"[{request_id}] Job {job_id} failed: {e}")
            self._update_job(job_id, status="failed", error=str(e), completed_at=time.time())
        finally:
            # Cleanup temp file
            if os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except:
                    pass

_service: Optional[TranscriptionService] = None

def get_transcription_service(config: ServerConfig) -> TranscriptionService:
    global _service
    if _service is None:
        _service = TranscriptionService(config)
    return _service
