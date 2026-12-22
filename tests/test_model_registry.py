import os

import pytest

yaml = pytest.importorskip("yaml")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_every_model_entry_is_complete():
    """A cut models.yaml still parses: moonshine:tiny had a string for args."""
    with open(os.path.join(ROOT, "models.yaml"), encoding="utf-8") as f:
        models = yaml.safe_load(f)
    for name, entry in models.items():
        assert {"module", "class", "args", "enabled"} <= set(entry), name
        assert isinstance(entry["args"], dict) and entry["args"], name
        assert os.path.exists(os.path.join(ROOT, *entry["module"].split(".")) + ".py"), name
    assert {"canary:1b", "moonshine:tiny", "voxtral:mini-3b-vllm", "cohere:transcribe-2.0-vllm"} <= set(models)
