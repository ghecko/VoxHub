"""Cohere vLLM Compose memory profile, without requiring Docker."""

import json
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
INTERPOLATION = re.compile(r"\$\{([A-Z0-9_]+):-([^}]*)\}")


def _command():
    compose = yaml.safe_load((ROOT / "docker-compose.yaml").read_text())
    return compose["services"]["cohere-vllm"]["command"]


def _argument(command, flag):
    return command[command.index(flag) + 1]


def _render(value, overrides=None):
    overrides = overrides or {}
    return INTERPOLATION.sub(
        lambda match: overrides.get(match.group(1), match.group(2)), value
    )


def test_gb10_memory_profile_defaults():
    command = _command()

    assert _render(_argument(command, "--max-num-seqs")) == "8"
    assert _render(_argument(command, "--max-num-batched-tokens")) == "8192"
    assert _render(_argument(command, "--gpu-memory-utilization")) == "0.12"
    assert int(_render(_argument(command, "--kv-cache-memory-bytes"))) == 384 * 1024 * 1024

    compilation = json.loads(_render(_argument(command, "--compilation-config")))
    assert compilation["max_cudagraph_capture_size"] == 8
    assert compilation["decode_cudagraph_capture_request_sizes"] == [1, 2, 4, 8]
    assert compilation["custom_ops"] == [
        "none",
        "+rotary_embedding",
        "+silu_and_mul",
    ]


def test_previous_profile_can_be_restored_with_overrides():
    command = _command()
    overrides = {
        "COHERE_VLLM_MAX_SEQS": "16",
        "COHERE_VLLM_MAX_BATCH": "16384",
        # Former automatic KV suggestion measured on the test GB10.
        "COHERE_VLLM_KV_CACHE_BYTES": "7182171157",
        "COHERE_VLLM_CUDAGRAPH_SIZE": "16",
        "COHERE_VLLM_DECODE_CUDAGRAPHS": "[1,2,4,8,16]",
    }

    assert _render(_argument(command, "--max-num-seqs"), overrides) == "16"
    assert _render(_argument(command, "--max-num-batched-tokens"), overrides) == "16384"
    assert _render(_argument(command, "--kv-cache-memory-bytes"), overrides) == "7182171157"

    compilation = json.loads(
        _render(_argument(command, "--compilation-config"), overrides)
    )
    assert compilation["max_cudagraph_capture_size"] == 16
    assert compilation["decode_cudagraph_capture_request_sizes"] == [1, 2, 4, 8, 16]
