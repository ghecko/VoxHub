"""Keep the documented Cohere deployment examples aligned with Compose."""

import json
import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


def test_standalone_launcher_defaults():
    script = (ROOT / "docs/examples/cohere-vllm-standalone.sh").read_text()

    assert 'MAX_SEQS="${COHERE_VLLM_MAX_SEQS:-8}"' in script
    assert 'MAX_BATCH="${COHERE_VLLM_MAX_BATCH:-8192}"' in script
    assert 'KV_CACHE_BYTES="${COHERE_VLLM_KV_CACHE_BYTES:-402653184}"' in script
    assert 'CUDAGRAPH_SIZE="${COHERE_VLLM_CUDAGRAPH_SIZE:-8}"' in script
    assert 'DECODE_CUDAGRAPHS="${COHERE_VLLM_DECODE_CUDAGRAPHS:-[1,2,4,8]}"' in script
    assert 'BIND_ADDRESS="${COHERE_VLLM_BIND_ADDRESS:-127.0.0.1}"' in script
    assert 'NETWORK_ALIAS="${COHERE_VLLM_NETWORK_ALIAS:-cohere-vllm}"' in script
    assert "--kv-cache-memory-bytes \"$KV_CACHE_BYTES\"" in script


def test_standalone_launcher_builds_a_valid_command(tmp_path):
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"volume\" ]]; then exit 0; fi\n"
        "printf '%s\\n' \"$@\"\n"
    )
    fake_docker.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    env.update(
        {
            "COHERE_VLLM_CONTAINER": "cohere-doc-test",
            "COHERE_VLLM_PORT": "5805",
            "COHERE_VLLM_HF_VOLUME": "cohere-doc-test-cache",
            "COHERE_VLLM_NETWORK": "voxhub_default",
            "COHERE_VLLM_NETWORK_ALIAS": "cohere-doc-test",
            "COHERE_VLLM_CPUSET": "5-9,15-19",
            "COHERE_HF_OFFLINE": "1",
            "HF_TOKEN": "hf_secret_for_test",
        }
    )
    result = subprocess.run(
        [str(ROOT / "docs/examples/cohere-vllm-standalone.sh")],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    args = result.stdout.splitlines()[:-1]  # Drop the launcher's final status line.

    def argument(flag):
        return args[args.index(flag) + 1]

    assert args[0] == "run"
    assert argument("--name") == "cohere-doc-test"
    assert argument("-p") == "127.0.0.1:5805:8000"
    assert argument("--network") == "voxhub_default"
    assert argument("--network-alias") == "cohere-doc-test"
    assert argument("--cpuset-cpus") == "5-9,15-19"
    assert argument("--max-num-seqs") == "8"
    assert argument("--max-num-batched-tokens") == "8192"
    assert argument("--kv-cache-memory-bytes") == "402653184"
    assert "HF_HUB_OFFLINE=1" in args
    # The token is passed by name, never by value, on the docker command line.
    assert "HF_TOKEN" in args
    assert "HUGGING_FACE_HUB_TOKEN" in args
    assert "hf_secret_for_test" not in result.stdout

    compilation = json.loads(argument("--compilation-config"))
    assert compilation["max_cudagraph_capture_size"] == 8
    assert compilation["decode_cudagraph_capture_request_sizes"] == [1, 2, 4, 8]


def test_llama_swap_example_uses_the_same_profile():
    path = ROOT / "docs/examples/cohere-llama-swap.yaml"
    config = yaml.safe_load(path.read_text())
    command = config["macros"]["cohere-server"] + config["models"]["cohere-vllm"]["cmd"]

    assert "docker run --init --rm --gpus all" in command
    # Localhost only: the server has no authentication.
    assert "-p 127.0.0.1:${PORT}:8000" in command
    assert "--max-num-seqs 8" in command
    assert "--max-num-batched-tokens 8192" in command
    assert "--kv-cache-memory-bytes 402653184" in command
    assert '"max_cudagraph_capture_size":8' in command
    assert '"decode_cudagraph_capture_request_sizes":[1,2,4,8]' in command
    assert config["models"]["cohere-vllm"]["checkEndpoint"] == "/health"
    assert config["models"]["cohere-vllm"]["cmdStop"] == "docker stop ${MODEL_ID}"


def test_readme_links_to_the_deployment_guide_and_examples():
    readme = (ROOT / "README.md").read_text()

    assert "docs/cohere-vllm-deployment.md" in readme
    assert "docs/examples/cohere-vllm-standalone.sh" in readme
    assert "docs/examples/cohere-llama-swap.yaml" in readme
