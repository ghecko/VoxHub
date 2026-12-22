# Cohere Transcribe 2 with vLLM

Cohere Transcribe 2 can run through VoxHub Compose, as a standalone OpenAI-compatible server, or behind llama-swap for on-demand GPU sharing. The model is public and the official `vllm/vllm-openai:cohere-asr-v2` image has amd64 and arm64 variants.

## Choose a deployment

| Deployment | Best for | Typical `COHERE_VLLM_URL` |
| :--- | :--- | :--- |
| [VoxHub Compose](#1-voxhub-compose) | Managed startup with the rest of VoxHub | `http://cohere-vllm:8000/v1` on the shared Compose network |
| [Standalone vLLM](#2-standalone-vllm-without-voxhub) | Using the OpenAI audio API without VoxHub | `http://127.0.0.1:5804/v1` when VoxHub runs on the host |
| [llama-swap](#3-llama-swap-on-demand-loading) | Loading ASR on demand beside an LLM | `http://127.0.0.1:8080/upstream/cohere-vllm/v1` when VoxHub runs on the host |

> **Docker networking:** `127.0.0.1` inside a container refers to that container, not the host. If VoxHub runs in Docker, attach the vLLM container to the same user-defined network and use its name or alias, typically `http://cohere-vllm:8000/v1`. Do not use the host's `127.0.0.1` from inside VoxHub.

The examples default to the profile measured on an NVIDIA GB10 on 2026-12-21: **8 sequences, 8192 batched tokens, 8 CUDA graphs and an explicit 384 MiB KV cache**. It used about **5.9 GiB GPU after a 230 s file**, versus 12.45 GiB with the previous automatic KV cache. Warm latency was 1.55 s versus 1.49 s, with similar latency for four concurrent 30 s dictations. These are measurements on one workload, not guarantees; greedy vLLM output can vary by a few words between runs.

## 1. VoxHub Compose

From the repository root:

```bash
docker compose --profile cohere-vllm up -d --build voxhub-api cohere-vllm
```

VoxHub then uses `cohere:transcribe-2.0-vllm` and defaults to `http://cohere-vllm:8000/v1`. The Compose defaults and all `COHERE_VLLM_*` overrides are documented in the [README environment reference](../README.md#configuration) and in `.env.example`.

## 2. Standalone vLLM without VoxHub

### Start the server

The launcher creates a named Hugging Face cache volume and publishes the server only on localhost by default:

```bash
chmod +x docs/examples/cohere-vllm-standalone.sh
./docs/examples/cohere-vllm-standalone.sh
```

The first start downloads the weights. For an offline subsequent start:

```bash
COHERE_HF_OFFLINE=1 ./docs/examples/cohere-vllm-standalone.sh
```

To stop it (the launcher uses `--rm`, so the container is removed):

```bash
docker stop cohere-vllm
```

### Transcribe directly

The standalone served model name is **`cohere`**, not the VoxHub registry key:

```bash
curl -X POST http://127.0.0.1:5804/v1/audio/transcriptions \
  -F model=cohere \
  -F language=fr \
  -F transcript_mode=clean \
  -F file=@audio/dictation.wav
```

Word timestamps are also available directly from vLLM:

```bash
curl -X POST http://127.0.0.1:5804/v1/audio/transcriptions \
  -F model=cohere \
  -F language=fr \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' \
  -F file=@audio/dictation.wav
```

### Use this standalone server from VoxHub

If VoxHub runs directly on the host, set in `.env`:

```bash
VOXHUB_MODEL=cohere:transcribe-2.0-vllm
COHERE_VLLM_URL=http://127.0.0.1:5804/v1
```

If VoxHub runs in Docker, put both containers on the same network instead. Start VoxHub first so that Compose creates `voxhub_default` itself: a network created by hand under that name triggers a warning, or an error with some Compose versions. The prefix is the Compose project name, by default the lowercase name of the repository folder.

```bash
docker compose up -d voxhub-api
COHERE_VLLM_NETWORK=voxhub_default ./docs/examples/cohere-vllm-standalone.sh
```

Then use `COHERE_VLLM_URL=http://cohere-vllm:8000/v1` in VoxHub's container environment.

### Launcher settings

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `COHERE_VLLM_PORT` | `5804` | Host port |
| `COHERE_VLLM_BIND_ADDRESS` | `127.0.0.1` | Host bind address; keep localhost unless remote access is intentional |
| `COHERE_VLLM_NETWORK` | empty | Optional Docker network for container clients |
| `COHERE_VLLM_NETWORK_ALIAS` | `cohere-vllm` | DNS alias used on that network |
| `COHERE_VLLM_CPUSET` | empty | Optional CPU cores, e.g. `5-9,15-19` on GB10 |
| `COHERE_VLLM_MAX_SEQS` | `8` | `--max-num-seqs` |
| `COHERE_VLLM_MAX_BATCH` | `8192` | `--max-num-batched-tokens` |
| `COHERE_VLLM_KV_CACHE_BYTES` | `402653184` | Explicit 384 MiB KV cache |
| `COHERE_VLLM_CUDAGRAPH_SIZE` | `8` | Maximum CUDA graph capture size |
| `COHERE_VLLM_DECODE_CUDAGRAPHS` | `[1,2,4,8]` | Decode graph request sizes |
| `COHERE_VLLM_GPU_MEM` | `0.12` | Startup free-memory guard; raise it on smaller discrete GPUs, e.g. `0.50` |
| `COHERE_HF_OFFLINE` | `0` | Set to `1` after the weights have been cached |

The explicit KV allocation takes precedence over automatic KV sizing. `COHERE_VLLM_GPU_MEM` remains the startup free-memory check; it is not the KV cache size.

## 3. llama-swap on-demand loading

A complete minimal configuration is provided in [`examples/cohere-llama-swap.yaml`](examples/cohere-llama-swap.yaml). Validate and start it with your llama-swap binary:

```bash
llama-swap -config docs/examples/cohere-llama-swap.yaml -validate
llama-swap -config docs/examples/cohere-llama-swap.yaml -listen 127.0.0.1:8080
```

The first request loads the container. Subsequent requests reuse it until it is unloaded:

```bash
curl http://127.0.0.1:8080/upstream/cohere-vllm/v1/models

curl -X POST http://127.0.0.1:8080/upstream/cohere-vllm/v1/audio/transcriptions \
  -F model=cohere \
  -F language=fr \
  -F transcript_mode=clean \
  -F file=@audio/dictation.wav
```

For VoxHub on the host, use:

```bash
COHERE_VLLM_URL=http://127.0.0.1:8080/upstream/cohere-vllm/v1
```

For VoxHub in Docker, direct access to the container over a shared Docker network is usually simpler than routing through a host-bound llama-swap listener.

### Optional GB10 and VoxHub network flags

Add these lines to the `cohere-server` macro when needed:

```yaml
--cpuset-cpus 5-9,15-19
--network voxhub_default
--network-alias cohere-vllm
```

Start VoxHub with Compose first so that `voxhub_default` exists; do not create it by hand. The example intentionally leaves them out so it also works as a minimal standalone configuration.

### Optional STT swap group

To swap between ASR backends while keeping an LLM in another group loaded, define a separate group with `exclusive: false`:

```yaml
groups:
  stt:
    swap: true
    exclusive: false
    members:
      - cohere-vllm
      - voxtral-vllm  # only if this model is also defined
```

### Operation and reload safety

- **Unload only Cohere:**

  ```bash
  curl -X POST http://127.0.0.1:8080/api/models/unload/cohere-vllm
  ```

- **Unload every local model:** `GET /unload` and `POST /api/models/unload` both unload all local models. Do not use them for a Cohere-only restart.
- **Changing `cmd` requires a configuration reload.** A targeted unload does not refresh the command stored in the running llama-swap process.
- **llama-swap v280 reload warning:** `kill -HUP <pid>` reloads the file but shuts down all running local models, including LLMs in other groups. The listener stays up, but models must be loaded again. Plan the downtime; this is not a Cohere-only restart.

## Restore the previous profile

The previous profile used 16 sequences, 16384 batched tokens, 16 graphs and decode sizes `[1,2,4,8,16]`, with automatic KV sizing. Restore those values in Compose, the standalone launcher or the llama-swap example. To restore automatic KV sizing, remove `--kv-cache-memory-bytes` and its value rather than setting a new byte count.
