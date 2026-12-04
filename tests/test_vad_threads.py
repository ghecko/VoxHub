"""Silero must run on one torch thread, whatever thread calls it.

``core.vad`` is loaded for real; torch, the diarization stack and the
``silero_vad`` package are replaced by stubs that only keep track of the
thread setting, so this runs without torch.
"""
import importlib.util
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

np = pytest.importorskip("numpy")

REGIONS = [{"start": 0.5, "end": 1.5}]


@pytest.fixture
def vad(monkeypatch):
    """``core.vad`` and the state of the fake torch: a worker thread that
    used torch before ``silero_vad`` was imported, still on 20 threads."""
    state = types.SimpleNamespace(threads=20, set_calls=[], seen_by_model=[])

    def set_num_threads(count):
        state.threads = count
        state.set_calls.append(count)

    def get_speech_timestamps(wav, model, **kwargs):
        state.seen_by_model.append(state.threads)
        return [dict(region) for region in REGIONS]

    stubs = {
        "torch": dict(
            get_num_threads=lambda: state.threads,
            set_num_threads=set_num_threads,
            from_numpy=lambda array: array,
        ),
        "silero_vad": dict(
            load_silero_vad=lambda: object(),
            get_speech_timestamps=get_speech_timestamps,
        ),
        "core.diarize": dict(DiarizationAnalyzer=object),
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location(
        "core_vad_under_test", os.path.join(ROOT, "core", "vad.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, state


def _audio():
    return np.zeros(32000, dtype=np.float32)


def test_a_thread_left_on_many_torch_threads_is_brought_to_one(vad):
    module, state = vad

    regions = module.SileroVAD().detect(_audio())

    assert regions == REGIONS
    assert state.seen_by_model == [1]  # the model itself ran on one thread
    assert state.set_calls == [1]


def test_the_setting_is_made_once_per_thread(vad):
    module, state = vad
    silero = module.SileroVAD()

    for _ in range(3):
        silero.detect(_audio())

    assert state.seen_by_model == [1, 1, 1]
    assert state.set_calls == [1]


def test_a_thread_already_on_one_is_left_alone(vad):
    module, state = vad
    state.threads = 1

    module.SileroVAD().detect(_audio())
    module._one_torch_thread()

    assert state.seen_by_model == [1]
    assert state.set_calls == []
