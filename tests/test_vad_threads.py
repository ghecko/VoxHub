"""Silero must run on one torch thread, whatever thread calls it.

``core.vad`` is loaded for real; torch, the diarization stack and the
``silero_vad`` package are replaced by stubs that only keep track of the
thread setting, so this runs without torch.
"""
import importlib.util
import logging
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


def test_the_clock_finds_the_one_window_that_stalled(vad, monkeypatch):
    module, _ = vad
    # Seconds at which the clock is created, then at the end of each window
    ticks = iter([10.0, 10.0003, 10.0006, 10.3606, 10.3609, 10.3669])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))

    clock = module._WindowClock()
    for _ in range(5):
        clock(20.0)

    assert clock.count == 5
    assert clock.slowest_at == 2 and abs(clock.slowest - 0.36) < 1e-6
    assert clock.slow == 2  # the stall, and the 6 ms window at the end


def test_windows_are_timed_only_if_silero_can_report_them(vad):
    module, state = vad
    # The stub of silero_vad has no progress callback, like an old release
    silero = module.SileroVAD()
    assert silero._times_windows is False
    assert silero.detect(_audio()) == REGIONS

    def with_progress(wav, model, progress_tracking_callback=None, **kwargs):
        for _ in range(4):
            progress_tracking_callback(25.0)
        state.seen_by_model.append("timed")
        return [dict(region) for region in REGIONS]

    sys.modules["silero_vad"].get_speech_timestamps = with_progress
    silero = module.SileroVAD()
    assert silero._times_windows is True
    assert silero.detect(_audio()) == REGIONS
    assert state.seen_by_model[-1] == "timed"


def _timed_run(module, monkeypatch, caplog, slow_windows, windows=100):
    """Run a detection whose first ``slow_windows`` windows take 6 ms and the
    others half a millisecond; return the log records about that run."""
    # The clock is read when the run starts, when the window clock is made,
    # once per window and when the run ends
    steps = iter([0.0, 0.0] + [0.006] * slow_windows + [0.0005] * (windows - slow_windows) + [0.0])
    now = [50.0]

    def perf_counter():
        now[0] += next(steps)
        return now[0]

    def with_progress(wav, model, progress_tracking_callback=None, **kwargs):
        for _ in range(windows):
            progress_tracking_callback(1.0)
        return [dict(region) for region in REGIONS]

    monkeypatch.setitem(sys.modules["silero_vad"].__dict__, "get_speech_timestamps", with_progress)
    silero = module.SileroVAD()
    monkeypatch.setattr(module.time, "perf_counter", perf_counter)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=module.logger.name):
        assert silero.detect(_audio()) == REGIONS
    monkeypatch.undo()
    return [record for record in caplog.records if "windows in" in record.getMessage()]


def test_a_row_of_slow_windows_is_reported_with_the_cores(vad, monkeypatch, caplog):
    module, state = vad
    state.threads = 1

    (record,) = _timed_run(module, monkeypatch, caplog, slow_windows=30)

    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert "100 windows" in message and "30 over 5 ms" in message
    assert "core " in message and "VOXHUB_CPUSET" in message


def test_the_slow_windows_of_a_first_run_are_not_reported(vad, monkeypatch, caplog):
    module, state = vad
    state.threads = 1

    # Two slow windows out of a hundred: the model being compiled
    (record,) = _timed_run(module, monkeypatch, caplog, slow_windows=2)

    assert record.levelno == logging.DEBUG
    assert "VOXHUB_CPUSET" not in record.getMessage()


def test_a_thread_already_on_one_is_left_alone(vad):
    module, state = vad
    state.threads = 1

    module.SileroVAD().detect(_audio())
    module._one_torch_thread()

    assert state.seen_by_model == [1]
    assert state.set_calls == []
