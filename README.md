# VoxHub

**Multi-model transcription platform with an OpenAI-compatible API.** Run Cohere Transcribe 2, Voxtral, Whisper, Granite Speech, Moonshine, and Canary side-by-side — with VAD, speaker diarization, word alignment, and benchmarking. Optimized for NVIDIA Blackwell (GB10/GX10), CUDA, ROCm, and CPU.

<p align="center">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-10a37f" alt="OpenAI-compatible API">
  <img src="https://img.shields.io/badge/ASR-Multi--model-6e56cf" alt="Multi-model ASR">
  <img src="https://img.shields.io/badge/Deploy-Docker-2496ed" alt="Docker deployment">
  <img src="https://img.shields.io/badge/Hardware-GB10%20%7C%20CUDA%20%7C%20ROCm%20%7C%20CPU-0b6e4f" alt="Supported hardware">
</p>

## What VoxHub Does

VoxHub is an API-first transcription platform that lets you swap ASR backends without changing your client code. It exposes an OpenAI-compatible `/v1/audio/transcriptions` endpoint, so any client that works with the OpenAI Audio API (OpenHiNotes, TypingMind, etc.) works with VoxHub out of the box.

Under the hood, VoxHub orchestrates multiple transcription engines through a unified pipeline: audio loading, VAD segmentation, model inference, segment merging, and multi-format output — all configurable per request.

## Quick Start

### Docker (recommended)

```bash
# Private network shared with OpenHiNotes; must exist even without OpenHiNotes
docker network create hinotes-internal 2>/dev/null || true
docker compose up -d --build voxhub-api
```

The API is **not** published on a host port by default. To call it from the
host, as the examples below do, create a `docker-compose.override.yml` next to
`docker-compose.yaml` and run the `up` command again:

```yaml
services:
  voxhub-api:
    ports:
      - "127.0.0.1:8000:8000"
```

### Test it

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio/meeting.mp3 \
  -F model=whisper:turbo \
  -F response_format=verbose_json
```

### Manual

```bash
pip install -r requirements.txt
# Create a .env file with your HF_TOKEN (see .env.example)
python server.py
```

## Choose Your Setup

| Setup | Best for | Model weights in the VoxHub API | Guide |
| :--- | :--- | :--- | :--- |
| **Transformers** | Simplest setup, development and low volume | Loaded lazily in the API process | [Supported models](#supported-models) |
| **vLLM Compose** | Concurrent chunks and production use | None — remote vLLM container | [Cohere](#cohere-deployment) · [Voxtral](#enabling-the-vllm-backend) |
| **Standalone vLLM** | Using the OpenAI audio API without VoxHub | None | [Launcher and examples](docs/cohere-vllm-deployment.md#2-standalone-vllm-without-voxhub) |
| **llama-swap** | On-demand ASR beside an LLM | None | [YAML example and reload notes](docs/cohere-vllm-deployment.md#3-llama-swap-on-demand-loading) |

## Contents

| Start | Deploy | Operate |
| :--- | :--- | :--- |
| [Quick start](#quick-start) | [Supported models](#supported-models) | [API reference](#api-reference) |
| [Pipelines](#pipelines) | [Cohere deployment](#cohere-deployment) | [Configuration](#configuration) |
| [Benchmarking](#benchmarking) | [Deployment examples](docs/cohere-vllm-deployment.md) | [Architecture](#architecture) |

---

<details>
<summary><strong>Cross-project networking (OpenHiNotes)</strong></summary>

### Cross-project networking

The `voxhub-api` service is **not** published on a host port. It is reachable
only over a private Docker bridge network named `hinotes-internal`, owned by
the OpenHiNotes compose project. This keeps the API off the LAN — Caddy and
other proxy networks cannot see it.

VoxHub joins `hinotes-internal` as `external`, so the network must already
exist when VoxHub starts. Normally the OpenHiNotes stack creates it on its
own `docker compose up`. If you want to bring VoxHub up first, create it
manually (no-op if it already exists):

```bash
docker network create hinotes-internal 2>/dev/null || true
```

On the OpenHiNotes side, the **backend** service must also be on
`hinotes-internal` (the frontend doesn't need to be):

```yaml
services:
  backend:
    networks:
      - hinotes-internal     # already there for backend ↔ frontend / db
    environment:
      - VOXHUB_URL=http://voxhub-api:8000

networks:
  hinotes-internal:
    name: hinotes-internal
    driver: bridge           # owned by OpenHiNotes — declared without external:
```

After changing the OpenHiNotes backend's networks list, recreate it so the
new attachment takes effect (a plain `restart` won't pick up network
changes):

```bash
docker compose up -d --force-recreate backend
```

Verify resolution from inside the OpenHiNotes backend:

```bash
docker compose exec backend getent hosts voxhub-api
docker compose exec backend wget -qO- http://voxhub-api:8000/v1/models
```

> **Why not `proxy-net`?** `proxy-net` is the network Caddy uses to expose
> services to the LAN. Putting `voxhub-api` there would make it reachable —
> directly or via Caddy — from outside the host. `hinotes-internal` is a
> private bridge that nothing on the LAN can route to.

</details>

---

## Supported Models

| Family | Specifier | Backend | Key Strength |
| :--- | :--- | :--- | :--- |
| **Voxtral** | `voxtral:mini-3b`, `voxtral:small-24b` | Transformers | Beats Whisper large-v3 on FLEURS/Common Voice, HQ French/English |
| **Voxtral (vLLM)** | `voxtral:mini-3b-vllm`, `voxtral:small-24b-vllm` | vLLM (remote) | 3-10x throughput under load, paged attention |
| **Cohere Transcribe 2** | `cohere:transcribe-2.0` | Transformers | 2B, 14 languages, verbatim/clean modes, native language detection |
| **Cohere Transcribe 2 (vLLM)** | `cohere:transcribe-2.0-vllm` | vLLM (remote) | Official ASR v2 image, arm64/amd64, concurrent chunks, low API memory |
| **Whisper** | `whisper:large-v3`, `whisper:turbo`, `whisper:small` | Transformers | Global benchmark leader, extreme throughput |
| **Granite Speech** | `granite:1b-speech` | Transformers | IBM multilingual (en/fr/de/es/pt/ja), edge-friendly 1B |
| **Moonshine** | `moonshine:base`, `moonshine:tiny` | Transformers | Ultra-low latency, CPU-efficient |
| **Canary** | `canary:1b` | NeMo | SOTA accuracy, multi-task (ASR/translation) |

Models are defined in `models.yaml` and loaded lazily on first request.

### Cohere Transcribe 2: verbatim and clean

`cohere:transcribe-2.0` uses the native Transformers implementation, which
requires **Transformers 5.27+ and Python 3.11+**. It detects the language
natively and accepts the optional `transcript_mode` form field: `verbatim`
(the model default, including fillers and repetitions) or `clean` (without
those disfluencies, usually preferable for dictation).

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio/dictation.wav \
  -F model=cohere:transcribe-2.0 \
  -F language=fr \
  -F transcript_mode=clean \
  -F diarize=false \
  -F align=false
```

The parameter is optional everywhere. Backends without this capability keep
their existing behavior and return a warning rather than failing the request.
Cohere does not support free-form prompts or speaker diarization; VoxHub's
external diarization and word-alignment pipelines remain available.

<a id="cohere-deployment"></a>

#### Cohere with vLLM on DGX Spark / GB10

Use `cohere:transcribe-2.0-vllm` to keep the weights in a separate official
vLLM container and transcribe chunks concurrently. The image
`vllm/vllm-openai:cohere-asr-v2` has **arm64 and amd64 variants** and already
contains the matching Python/vLLM stack: no host Python upgrade is needed.

**Run it your way:** [VoxHub Compose](#cohere-deployment) ·
[standalone vLLM](docs/cohere-vllm-deployment.md#2-standalone-vllm-without-voxhub) ·
[llama-swap](docs/cohere-vllm-deployment.md#3-llama-swap-on-demand-loading) ·
[full deployment guide](docs/cohere-vllm-deployment.md).
Ready-to-use examples: [shell launcher](docs/examples/cohere-vllm-standalone.sh) ·
[llama-swap YAML](docs/examples/cohere-llama-swap.yaml).

```bash
# API + Cohere
docker compose --profile cohere-vllm up -d --build voxhub-api cohere-vllm

# Or only the Cohere server
docker compose --profile cohere-vllm up -d cohere-vllm

# Or Voxtral + Cohere + the API, for an A/B benchmark on the same GPU
docker compose --profile vllm --profile cohere-vllm up -d \
  voxhub-api voxtral-vllm cohere-vllm

curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio/dictation.wav \
  -F model=cohere:transcribe-2.0-vllm \
  -F language=fr -F transcript_mode=clean \
  -F diarize=false -F align=false
```

<details>
<summary><strong>GB10 memory profile, tuning and logs</strong></summary>

The 2B BF16 weights occupy about **4 GiB** before activations/cache. The default
GB10 profile, measured on 2026-12-21, uses **8 sequences, 8192 batched tokens,
8 CUDA graphs and an explicit 384 MiB KV cache**
(`COHERE_VLLM_KV_CACHE_BYTES=402653184`). On a 230 s test file it used about
**5.9 GiB GPU**, versus **12.45 GiB** with the previous automatic KV cache
(about 6.8 GiB). Warm latency was **1.55 s versus 1.49 s**, and four concurrent
30 s dictations took **0.70–0.73 s per request versus 0.69 s**. These are
measurements on one machine and workload, not guarantees; vLLM can also vary a
few words between runs.

`COHERE_VLLM_GPU_MEM=0.12` remains the startup free-memory guard (about 15 GiB
on a 128 GiB Spark); the explicit `--kv-cache-memory-bytes` value controls the actual
KV allocation instead of automatic sizing. The previous profile used 16
sequences, 16384 tokens, 16 graphs and decode sizes `[1,2,4,8,16]`. Override the
`COHERE_VLLM_*` variables to tune the profile, or remove `--kv-cache-memory-bytes`
and its value from `docker-compose.yaml` to restore automatic KV sizing. Check
the actual weight/cache lines and total GPU memory with:

```bash
docker logs cohere-vllm 2>&1 | grep -Ei 'weight|kv cache|memory|startup complete'
nvidia-smi
docker stats cohere-vllm
```

When VoxHub runs in Docker, use the container alias `http://cohere-vllm:8000/v1` on a shared network; `127.0.0.1` only refers to the host when used from the host. See the [deployment guide](docs/cohere-vllm-deployment.md) for standalone and llama-swap URLs.

</details>

> **Granite Speech note:** the model bundles a LoRA adapter that transformers
> enables during inference, so `peft` is required (already listed in
> `requirements.txt`). Transcription is driven by a chat template — VoxHub
> wraps the audio with `<|audio|>` plus a per-language instruction
> automatically; no extra configuration is needed.

### Voxtral: Transformers vs vLLM

Voxtral can be served two ways, side by side. Both backends are wired into the
same `/v1/audio/transcriptions` endpoint and differ only in the model
specifier you pass.

| | `voxtral:mini-3b` (Transformers) | `voxtral:mini-3b-vllm` (vLLM) |
| :--- | :--- | :--- |
| Process | In-process with VoxHub | Separate `voxtral-vllm` container |
| Memory footprint on VoxHub | Model loaded lazily in VoxHub GPU | Zero — VoxHub holds only an HTTP client |
| Throughput under load | Good | 3-10x higher (paged attention + continuous batching) |
| Extra infra | None | One extra compose service |
| Cold start | ~10-20 s on first request | ~60-120 s when the vllm service starts |
| Good for | Dev, low-volume, edge boxes | Production, concurrent users |

**Key point on memory:** enabling a Voxtral model in `models.yaml` does *not*
load it eagerly. Models load lazily on first request. For the vLLM variant,
the VoxHub API container stays light regardless — the weights live in the
`voxtral-vllm` container, which *does* hold them in GPU memory for its
lifetime. If you don't start the vllm profile, that cost is zero.

#### Enabling the vLLM backend

```bash
# Start VoxHub together with the vLLM server
docker compose --profile vllm up -d voxhub-api voxtral-vllm

# Or just the vLLM server (if VoxHub runs elsewhere)
docker compose --profile vllm up -d voxtral-vllm

# Use it by requesting the *-vllm model key:
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio/meeting.mp3 \
  -F model=voxtral:mini-3b-vllm
```

If the vllm service isn't running when a `-vllm` model is requested, VoxHub
fails fast with a message telling you which compose command to run.

#### Using a custom vLLM image

The `voxtral-vllm` service defaults to `vllm/vllm-openai:latest`, which works
on stock CUDA GPUs (Ampere / Ada / Hopper) and ROCm. On hardware that isn't
covered by upstream wheels — most notably **NVIDIA Spark / GB10 (Blackwell
sm_120)** — you'll need to build vLLM yourself against a matching CUDA base
(e.g. `nvcr.io/nvidia/pytorch:26.03-py3`) and point VoxHub at your image:

```bash
# In .env (or shell env before `docker compose up`)
VOXTRAL_VLLM_IMAGE=my-registry/vllm-spark:0.19.1
```

Two gotchas when swapping the image:

1. **Entrypoint.** The `command:` list in `docker-compose.yaml` assumes the
   upstream entrypoint (`vllm serve ...`). If your custom image ships a
   different entrypoint (e.g. bare `python` or a shell), the args will land
   in the wrong place. Either set `ENTRYPOINT ["vllm", "serve"]` in your
   Dockerfile, or override it in the compose service:

   ```yaml
   voxtral-vllm:
     entrypoint: ["vllm", "serve"]
     command:
       - "--model"
       - "${VOXTRAL_VLLM_MODEL_ID:-mistralai/Voxtral-Mini-3B-2507}"
       # … rest as-is
   ```

2. **`mistral-common[soundfile]`.** Voxtral's startup profiling instantiates
   a dummy `Audio` object, which imports `soundfile`. The upstream vLLM
   image includes it; custom builds frequently don't, and the engine dies
   with:

   ```text
   ImportError: `soundfile` is not installed.
   Please install it with `pip install mistral-common[soundfile]`
   ```

   Fix by adding `libsndfile1` (system) and `mistral-common[soundfile]`
   (pip) to your Dockerfile:

   ```dockerfile
   RUN apt-get update && apt-get install -y libsndfile1 && rm -rf /var/lib/apt/lists/*
   RUN pip install --no-cache-dir 'mistral-common[soundfile]'
   ```

#### Attention backend (Flash Attention 2)

The transformers-based `voxtral:*` backend now defaults to
`attn_implementation="flash_attention_2"` on Ampere/Ada/Hopper CUDA GPUs
(sm_80/86/89/90) — typically ~1.5-2x faster than SDPA on Voxtral. The
defaults resolve as follows:

- **Blackwell (sm_120/sm_121, GB10/B200 consumer)** → `eager`. SDPA's
  sliding-window kernel still crashes with `cudaErrorNotPermitted` on
  current torch builds, and upstream Dao-AILab/flash-attention does not
  ship official wheels for sm_120+ (only community builds).
- **CUDA (Ampere/Ada/Hopper)** → `flash_attention_2`, with a transparent
  fallback to `eager` + a log hint if the `flash-attn` wheel is missing.
- **ROCm / CPU** → `sdpa`.

To install `flash-attn` in a CUDA image for the speedup:

```bash
pip install flash-attn --no-build-isolation
```

Or override the resolution explicitly in `models.yaml`:

```yaml
voxtral:mini-3b:
  args:
    attn_implementation: sdpa          # or "eager", "flash_attention_2"
```

### Automatic Language Detection

Backends that need an explicit language hint (Granite Speech, Canary
multilingual mode, etc.) get one automatically: when a request omits
`language` (or passes `auto`), VoxHub probes the first 30 seconds of audio
with **whisper-tiny** and forwards the detected ISO-639-1 code to the active
backend. **Whisper, Voxtral and Cohere backends are skipped** — they detect language
natively and re-running detection would only add latency.

The probe model is small (~75 MB), loads in about a second on first use, and
adds well under a second of latency per job. Tune via env vars:

```bash
# Disable auto-detect entirely (clients must pass language= themselves)
VOXHUB_AUTO_DETECT_LANGUAGE=false

# Use a larger probe model if you need more accuracy on noisy audio
VOXHUB_LANG_DETECT_MODEL=openai/whisper-base
```

You can still force a language per request to skip detection:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio/meeting.mp3 \
  -F model=granite:1b-speech \
  -F language=fr
```

---

## Pipelines

VoxHub has two ways of combining transcription and diarization, selected
with `VOXHUB_PIPELINE` or per request with `pipeline=`:

```mermaid
graph LR
    A[Audio] --> S[Silero silences]
    S --> C[Chunks ~60 s<br/>speaker-agnostic]
    C --> T[ASR backend<br/>full context, concurrent on vLLM]
    A --> P[pyannote diarization<br/>whole file, in parallel]
    T --> AL[CTC forced alignment<br/>MMS_FA → word timestamps]
    AL --> R[Reconcile:<br/>word → overlapping speaker turn]
    P --> R
    R --> G[Regroup into segments<br/>speaker change / pause > 1 s]
```

**`wordalign` (default)** is the WhisperX-style flow above. The ASR model
sees long, silence-bounded chunks (so a 300 ms "oui" is transcribed with the
sentence around it instead of alone), diarization runs concurrently on the
full file, and speakers are attached *per word* by projecting each aligned
word onto the pyannote turns. Overlapping speech is resolved word by word
instead of being trimmed, short interjections survive with the right label,
and the output carries word timestamps (`timestamp_granularities[]=word`)
and a per-segment `confidence`. When a chunk comes back empty (dropped
repetition loop, vLLM timeout) it is retried on its two halves rather than
lost, and what still has no text is reported (`warnings`, `untranscribed`).
With Cohere Transcribe 2 on vLLM the model times its own words and the CTC
aligner is only loaded for a chunk whose times are unusable
(`VOXHUB_NATIVE_WORD_TIMES`).

**`legacy`** is the original flow: VAD/diarization first, then each speaker
turn is transcribed on its own. It needs no aligner model and remains
available for A/B benchmarks (see `bench/`). Its VAD strategies are below.

Speaker-count hints (`num_speakers`, or `min_speakers`/`max_speakers`) are
forwarded to pyannote in both pipelines and are the single most effective
lever against over-segmentation of one speaker into two labels.

## VAD & Diarization (legacy pipeline)

VoxHub supports four VAD strategies, selectable per request or via config:

| Mode | Description | Best For |
| :--- | :--- | :--- |
| `silero` | Fast, lightweight Silero VAD | Speed-first workflows |
| `pyannote` | High-accuracy Pyannote segmentation + speaker diarization | Production quality |
| `hybrid` | Silero gate + Pyannote refiner with confidence-based safety net | Best recall + precision |
| `none` | No segmentation — process entire audio as one segment | Pre-segmented audio |

### Hybrid Mode (Refined Gating)

The hybrid pipeline uses Silero as a sensitive gate (threshold `0.35`) to capture all potential speech, then passes the audio to Pyannote for fine-grained segmentation and speaker labeling. A safety-net override keeps high-confidence Silero segments (probability > `0.8`) even if Pyannote disagrees.

```bash
# CLI
python main.py audio/meeting.mp3 --vad hybrid --diarize

# Tune the thresholds
python main.py audio/meeting.mp3 --vad hybrid --silero-threshold 0.3 --override-threshold 0.85
```

### Segment Post-Processing

After diarization, segments go through two optional post-processing layers before transcription. This fixes the common issue where Pyannote splits a speaker's turn at a short interjection (e.g. "ok", "yeah", "better"), producing mis-aligned timestamps.

**Layer 1 — Segment Sanitizer** (on by default)

Rule-based, no ML overhead. Handles two issues:

1. **Micro-turn absorption**: When speaker A is interrupted by a very short speaker B turn (< `--min-turn` seconds) and speaker A resumes immediately after, the two A segments are merged into one continuous turn. The interjection is dropped — its audio falls within the merged range and is captured by the ASR model.
2. **Overlap resolution**: When two segments overlap in time, the shorter one is trimmed so the timeline is strictly sequential.

```bash
# Default: absorb turns shorter than 1.5s
python main.py audio/meeting.mp3 --vad pyannote --diarize

# More aggressive: absorb turns shorter than 2.5s
python main.py audio/meeting.mp3 --vad pyannote --diarize --min-turn 2.5

# Disable sanitization entirely
python main.py audio/meeting.mp3 --vad pyannote --diarize --no-sanitize
```

**Layer 2 — Wav2Vec2 Boundary Refinement** (opt-in via `--refine-boundaries`)

Uses wav2vec2's CTC frame-level probabilities to snap each segment boundary to the exact speech onset/offset. For each boundary, a ±1s audio window is analyzed to find where speech actually starts and ends at the frame level. Useful when Pyannote's boundary is off by a few hundred milliseconds — enough to clip the first or last word.

```bash
python main.py audio/meeting.mp3 --vad hybrid --diarize --refine-boundaries
```

---

## API Reference

### Transcription (Synchronous)

`POST /v1/audio/transcriptions` — OpenAI-compatible. Supports `json`, `verbose_json`, `text`, `srt`, `vtt` formats.

### Transcription (Async Jobs)

For long audio files, use the Jobs API:

1. `POST /v1/audio/transcriptions/jobs` — Submit a job. Returns `job_id` and status/result links.
2. `GET /v1/audio/transcriptions/jobs/{job_id}` — Poll status. Returns `status` (`pending`, `processing`, `completed`, `failed`), `stage` (`loading`, `vad`, `transcribing`, or `null` when done), and `progress` (0-100%).
3. `GET /v1/audio/transcriptions/jobs/{job_id}/result` — Get the full result once completed.

```bash
python test_jobs.py audio/your_audio_file.mp3
```

### Model Management

- `GET /v1/models` — List available models (OpenAI format)
- `GET /models/list` — List currently loaded models (in VRAM)
- `POST /models/load` — Pre-load a model
- `POST /models/unload` — Free VRAM
- `POST /models/free` — Release pyannote, aligner, language detector, boundary refiner and embedding model, then empty the CUDA cache (`unload_models=true` also drops the transcribers; 409 while a job runs). Set `VOXHUB_IDLE_FREE_SECONDS=N` to do it automatically after N idle seconds.

---

## Configuration

### Environment Variables (.env)

<details>
<summary><strong>Show the environment variable reference</strong></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VOXHUB_MODEL` | `whisper:turbo` | Default transcription model |
| `VOXHUB_PIPELINE` | `wordalign` | `wordalign` (chunks ∥ diarize → align → per-word speakers) or `legacy` (diarize → transcribe turns) |
| `VOXHUB_ALIGN_MODEL` | `MMS_FA` | CTC aligner for `wordalign`: a `torchaudio.pipelines` bundle name or a HF `Wav2Vec2ForCTC` id |
| `VOXHUB_CHUNK_TARGET_DURATION` | `60` | Preferred chunk length in seconds (`wordalign`) |
| `VOXHUB_CHUNK_MAX_DURATION` | `180` | Hard ceiling on chunk length (`wordalign`) |
| `VOXHUB_TRANSCRIBE_CONCURRENCY` | `4` | Concurrent chunk requests to a remote vLLM backend (`wordalign`) |
| `VOXHUB_NATIVE_WORD_TIMES` | `true` | Use the word times of backends that give them (Cohere Transcribe 2 on vLLM) instead of the CTC aligner, which is then only loaded for a chunk they could not time. The other backends always use the aligner |
| `VOXHUB_EXCLUSIVE_TURNS` | `false` | Label words with pyannote's exclusive diarization (one speaker at a time). Compare first: `bench/README.md` |
| `VOXHUB_SPEAKER_SAME_VOICE_THRESHOLD` | `0.20` | Speaker clusters closer than this merge even when `num_speakers` asks for more. `0` = the count always wins |
| `VOXHUB_MAX_FAILED_FRACTION` | `0.2` | Share of the speech that may be missing because of failed chunks before the whole transcription fails (`0` = any failed chunk fails it). The holes are listed in `untranscribed` |
| `VOXHUB_SEGMENT_MAX_PAUSE` | `1.0` | Silence (s) that starts a new display segment (`wordalign`) |
| `VOXHUB_VAD` | `hybrid` | VAD mode (legacy pipeline): `silero`, `pyannote`, `hybrid`, `none` |
| `VOXHUB_DIARIZE` | `true` | Enable speaker diarization |
| `VOXHUB_SILERO_THRESHOLD` | `0.35` | Silero gate sensitivity (hybrid mode) |
| `VOXHUB_OVERRIDE_THRESHOLD` | `0.8` | Confidence override cutoff (hybrid mode) |
| `VOXHUB_MIN_TURN_DURATION` | `1.5` | Speaker turns shorter than this (seconds) are absorbed |
| `VOXHUB_REFINE_BOUNDARIES` | `false` | Enable wav2vec2 boundary snapping |
| `VOXHUB_API_KEY` | — | Optional API authentication |
| `VOXHUB_DEVICE` | `auto` | Hardware: `auto`, `cuda`, `rocm`, `cpu` |
| `HF_TOKEN` | — | Required for Pyannote/hybrid VAD and gated models |
| `VOXTRAL_VLLM_URL` | `http://voxtral-vllm:8000/v1` | Base URL of the vLLM server (used by `voxtral:*-vllm` models) |
| `VOXTRAL_VLLM_API_KEY` | `EMPTY` | API key passed to the vLLM server (only needed if vLLM was started with `--api-key`) |
| `VOXHUB_CPUSET` | *(all cores)* | CPU cores the `voxhub-api`, `voxtral-vllm` and `cohere-vllm` containers may run on, e.g. `5-9,15-19`. **DGX Spark / GB10:** set it to the fast cores, a request that wakes up on a slow one is several times slower. See "Machines with fast and slow cores" below; `python3 scripts/fast_cores.py` prints the value |
| `VOXTRAL_VLLM_TIMEOUT` | `120` | HTTP timeout in seconds for vLLM transcription calls |
| `VOXTRAL_VLLM_RETRIES` | `3` | Number of retry attempts on transient vLLM errors |
| `VOXTRAL_VLLM_IMAGE` | `vllm/vllm-openai:latest` | Docker image for the `voxtral-vllm` service. Override when upstream doesn't support your GPU (e.g. Blackwell / GB10 — see "Using a custom vLLM image") |
| `VOXTRAL_VLLM_MODEL_ID` | `mistralai/Voxtral-Mini-3B-2507` | HF model id the `voxtral-vllm` container serves |
| `VOXTRAL_VLLM_TP` | `1` | `--tensor-parallel-size` passed to vLLM |
| `VOXTRAL_VLLM_MAX_LEN` | `32768` | `--max-model-len` passed to vLLM. Voxtral Mini is a 32k model (`max_position_embeddings=32768`); vLLM refuses higher values. 16384 is plenty for the wordalign pipeline (chunks <= 180 s) and frees KV-cache memory. |
| `VOXTRAL_VLLM_MAX_BATCH` | `8192` | `--max-num-batched-tokens` passed to vLLM |
| `VOXTRAL_VLLM_MAX_SEQS` | `16` | `--max-num-seqs` passed to vLLM |
| `VOXTRAL_VLLM_GPU_MEM` | `0.90` | `--gpu-memory-utilization` passed to vLLM. **DGX Spark / GB10:** the unified memory is reported as GPU memory, so use an absolute budget such as `0.12` (~15 GiB); 0.90 fails at startup with `Free memory ... is less than desired GPU memory utilization`. |
| `COHERE_VLLM_URL` | `http://cohere-vllm:8000/v1` | Base URL used by `cohere:transcribe-2.0-vllm` |
| `COHERE_VLLM_API_KEY` | `EMPTY` | Optional API key of the Cohere vLLM server |
| `COHERE_VLLM_IMAGE` | `vllm/vllm-openai:cohere-asr-v2` | Official Cohere ASR v2 image (arm64 + amd64), Python included |
| `COHERE_VLLM_MODEL_ID` | `CohereLabs/cohere-transcribe-2.0-vllm` | HF model id served by the `cohere-vllm` container |
| `COHERE_VLLM_MAX_SEQS` | `8` | `--max-num-seqs` passed to Cohere vLLM; measured GB10 balance between footprint and concurrent latency |
| `COHERE_VLLM_MAX_BATCH` | `8192` | `--max-num-batched-tokens` passed to Cohere vLLM |
| `COHERE_VLLM_KV_CACHE_BYTES` | `402653184` | Explicit 384 MiB KV cache passed as `--kv-cache-memory-bytes`; remove the Compose flag to restore automatic sizing |
| `COHERE_VLLM_CUDAGRAPH_SIZE` | `8` | `max_cudagraph_capture_size` in Cohere vLLM's compilation config |
| `COHERE_VLLM_DECODE_CUDAGRAPHS` | `[1,2,4,8]` | Decode CUDA graph request sizes in Cohere vLLM's compilation config |
| `COHERE_VLLM_GPU_MEM` | `0.12` | Startup free-memory guard on DGX Spark (~15 GiB); the explicit KV cache value controls KV allocation |

> **Tip — Language Detection**: Whisper models auto-detect the spoken language by default. If you're getting translated output (e.g., English text for French audio), set the `language` parameter explicitly in your request.

</details>

<details>
<summary><strong>CPU pinning on hybrid CPUs (GB10 and similar)</strong></summary>

### Machines with fast and slow cores (DGX Spark / GB10, hybrid CPUs)

Some CPUs mix fast and slow cores: the DGX Spark / GB10 has ten of each, and
recent Intel desktop and laptop chips have P-cores and E-cores. The kernel
runs a thread on whichever core it likes, and a request whose thread wakes up
on a slow core is several times slower until it is moved to a fast one.

On a GB10, with nothing else running, dictations of 5 to 19 s showed:

- a VAD of 0.35 to 0.75 s instead of 0.1 s on one request in five;
- Voxtral 2.6 to 3 times slower for tens of seconds at a time, with the GPU at
  28 % instead of 96 %: it was waiting for the CPU.

With the `voxhub-api` and `voxtral-vllm` containers kept on the fast cores,
neither showed in the bench that followed.

**1. Find the fast cores**, on the host:

```bash
python3 scripts/fast_cores.py
```

```text
cores 0-4      2808 MHz  capacity 718
cores 5-9      3900 MHz  capacity 997
cores 10-14    2808 MHz  capacity 731
cores 15-18    3900 MHz  capacity 1017
core  19       3900 MHz  capacity 1024

Fast cores: 5-9,15-19 (10 of 20). In .env:
VOXHUB_CPUSET=5-9,15-19
```

That is the output on a DGX Spark / GB10. On a machine whose cores are all
alike, the script says so and there is nothing to set. By hand, the same
information is in
`grep . /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`: the top
frequency of each core in kHz, the fast cores being those with the highest
values (a few percent apart is the same kind of core).

**2. Put the line it prints in `.env`.**

**3. Apply and check:**

```bash
docker compose up -d voxhub-api voxtral-vllm
docker inspect -f '{{.Name}} {{.HostConfig.CpusetCpus}}' voxhub-api voxtral-vllm
```

To try it first without recreating anything, on running containers (it lasts
until a container is recreated):

```bash
docker update --cpuset-cpus "5-9,15-19" voxhub-api voxtral-vllm
```

If you start vLLM yourself with `docker run`, pass `--cpuset-cpus` there.

**How to tell that it is happening.** VoxHub logs a warning when a VAD is slow
window after window, with the cores the thread ran on (here it started on a
slow one and was moved 0.7 s later):

```text
Silero: 304 windows in 0.826s on uvloop_0 (core 2 -> 5), 129 over 5 ms, slowest #70 0.006s. Slow run: ...
```

Other signs: `timings.vad` far above 10 to 20 ms per second of audio, or
`nvidia-smi` showing the GPU well below 100 % while a transcription runs.

</details>

### CLI Flags

```bash
python main.py audio.mp3 \
  --model whisper:turbo,voxtral:mini-3b \
  --vad hybrid \
  --diarize \
  --silero-threshold 0.35 \
  --override-threshold 0.8 \
  --min-turn 1.5 \
  --refine-boundaries \
  --precision fp16 \
  --benchmark
```

---

## Benchmarking

Benchmarking is available as an optional mode for profiling model performance.

```bash
# Benchmark specific models
python main.py audio/test.mp3 --model voxtral:mini-3b,whisper:turbo --benchmark

# Benchmark all registered models
python main.py audio/test.mp3 --model all --benchmark
```

When `--benchmark` is enabled, performance metrics are saved to `outputs/benchmarks.json`: RTF (Real-Time Factor), peak VRAM usage, and latency breakdown (model loading vs. VAD vs. transcription).

---

## Architecture

```mermaid
graph TD
    subgraph Input
        A[Audio File: .mp3, .wav, .m4a] --> B[FFmpeg Load & Normalize]
    end

    subgraph "VAD & Segmentation"
        B --> C{VAD Mode}
        C -->|silero| D[Silero VAD]
        C -->|pyannote| E[Pyannote Diarization]
        C -->|hybrid| F[Silero Gate + Pyannote Refiner]
        C -->|none| G[Full Audio Stream]

        D & E & F & G --> H[Speech Segments]
        H -.->|Cache| I[(.cache/vad)]
    end

    subgraph "Post-Processing"
        H --> H1[Segment Sanitizer]
        H1 -->|opt-in| H2[Wav2Vec2 Boundary Refiner]
        H2 --> H3[Clean Segments]
        H1 -->|default| H3
    end

    subgraph "ASR Registry"
        H3 --> J{Model Factory}
        J -->|voxtral:*| K[VoxtralTranscriber<br/>transformers, in-process]
        J -->|voxtral:*-vllm| KV[VoxtralVLLMTranscriber<br/>HTTP client]
        KV -.->|/v1/audio/transcriptions| KVS[(voxtral-vllm container<br/>vLLM server, holds weights)]
        J -->|whisper| L[WhisperTranscriber]
        J -->|moonshine| M[MoonshineTranscriber]
        J -->|canary| N[CanaryTranscriber]
    end

    subgraph "Output"
        K & KV & L & M & N --> O[Unified Format Engine]
        O --> P[JSON / MD / TXT / SRT / VTT]
        O -.-> Q[Benchmark Metrics]
    end
```

---

## Project Structure

```
api/                  FastAPI server, routers, formatters
  routers/            Endpoint handlers (transcriptions, models, health)
  config.py           Server configuration (Pydantic Settings)
  transcriber.py      Async transcription service with job management
core/
  chunking.py         Silence-bounded acoustic chunking (wordalign pipeline)
  align.py            CTC forced alignment, word → speaker assignment, regrouping (wordalign)
  vad.py              Unified VAD orchestrator (Silero, Pyannote, Hybrid)
  diarize.py          pyannote diarization wrapper
  segments.py         Segment post-processor (sanitizer + wav2vec2 boundary refiner, legacy)
  embeddings.py       Per-speaker voice embeddings (pyannote/embedding)
  lang_detect.py      Whisper-based language probe
  registry.py         models.yaml loader / transcriber factory
  transcribe*.py      ASR backends (Voxtral, Voxtral-vLLM, Whisper, Granite, Moonshine, Canary)
bench/                cpWER / DER benchmark harness (legacy vs wordalign vs any backend)
scripts/              fast_cores.py: which CPU cores to set in VOXHUB_CPUSET
tests/                Unit tests for the pure-Python pipeline pieces (pytest)
main.py               CLI entry point
server.py             API entry point
models.yaml           Model registry
```
