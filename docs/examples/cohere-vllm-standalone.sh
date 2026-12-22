#!/usr/bin/env bash
# Start Cohere Transcribe 2 with the measured GB10 memory/latency profile.
# All settings can be overridden through the environment; see the guide in
# docs/cohere-vllm-deployment.md.
set -euo pipefail

IMAGE="${COHERE_VLLM_IMAGE:-vllm/vllm-openai:cohere-asr-v2}"
MODEL_ID="${COHERE_VLLM_MODEL_ID:-CohereLabs/cohere-transcribe-2.0-vllm}"
CONTAINER_NAME="${COHERE_VLLM_CONTAINER:-cohere-vllm}"
PORT="${COHERE_VLLM_PORT:-5804}"
BIND_ADDRESS="${COHERE_VLLM_BIND_ADDRESS:-127.0.0.1}"
HF_VOLUME="${COHERE_VLLM_HF_VOLUME:-cohere-hf-cache}"
MAX_SEQS="${COHERE_VLLM_MAX_SEQS:-8}"
MAX_BATCH="${COHERE_VLLM_MAX_BATCH:-8192}"
GPU_MEM="${COHERE_VLLM_GPU_MEM:-0.12}"
KV_CACHE_BYTES="${COHERE_VLLM_KV_CACHE_BYTES:-402653184}"
CUDAGRAPH_SIZE="${COHERE_VLLM_CUDAGRAPH_SIZE:-8}"
DECODE_CUDAGRAPHS="${COHERE_VLLM_DECODE_CUDAGRAPHS:-[1,2,4,8]}"
CPUSET="${COHERE_VLLM_CPUSET:-}"
NETWORK="${COHERE_VLLM_NETWORK:-}"
NETWORK_ALIAS="${COHERE_VLLM_NETWORK_ALIAS:-cohere-vllm}"

docker volume create "$HF_VOLUME" >/dev/null

args=(
  run -d --init --rm --gpus all
  --ipc=host --shm-size=4g
  --name "$CONTAINER_NAME"
  -p "${BIND_ADDRESS}:${PORT}:8000"
  -e HF_HOME=/hf
  -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912
)

if [[ -n "${HF_TOKEN:-}" ]]; then
  # Pass the names only: docker reads the values from the environment, so the
  # token does not show up in the process list.
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
  args+=(-e HF_TOKEN -e HUGGING_FACE_HUB_TOKEN)
fi
if [[ "${COHERE_HF_OFFLINE:-0}" == "1" ]]; then
  args+=(-e HF_HUB_OFFLINE=1)
fi
if [[ -n "$CPUSET" ]]; then
  args+=(--cpuset-cpus "$CPUSET")
fi
if [[ -n "$NETWORK" ]]; then
  args+=(--network "$NETWORK" --network-alias "$NETWORK_ALIAS")
fi

args+=(
  -v "${HF_VOLUME}:/hf"
  "$IMAGE"
  "$MODEL_ID"
  --served-model-name cohere
  --trust-remote-code
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCH"
  --gpu-memory-utilization "$GPU_MEM"
  --kv-cache-memory-bytes "$KV_CACHE_BYTES"
  --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}'
  --compilation-config "{\"custom_ops\":[\"none\",\"+rotary_embedding\",\"+silu_and_mul\"],\"max_cudagraph_capture_size\":${CUDAGRAPH_SIZE},\"decode_cudagraph_capture_request_sizes\":${DECODE_CUDAGRAPHS}}"
  --host 0.0.0.0
  --port 8000
)

docker "${args[@]}"
printf 'Cohere vLLM started at http://127.0.0.1:%s/v1 (served model: cohere)\n' "$PORT"
