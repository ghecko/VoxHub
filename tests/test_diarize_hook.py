"""The pyannote hook: progress, stop, exclusive turns. pyannote is a stub that
calls the hook as pyannote.audio 4 does (``total``/``completed`` included)."""
import functools
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
np = pytest.importorskip("numpy")


class _Annotation:
    def __init__(self, *turns):
        self.turns = turns

    def itertracks(self, yield_label=True):
        for start, end, speaker in self.turns:
            yield types.SimpleNamespace(start=start, end=end), "_", speaker


class _Pipeline:
    runs = 0

    def __call__(self, file, hook=None, **hints):
        self.runs += 1
        self.batches = 0
        if hook is not None:
            hook = functools.partial(hook, file=file)
            for step in ("segmentation", "embeddings"):
                for done in range(4):
                    hook(step, None, total=4, completed=done)
                    self.batches += 1
            hook("discrete_diarization", object())
        return types.SimpleNamespace(
            speaker_diarization=_Annotation((0.0, 2.0, "A"), (1.0, 3.0, "B")),
            exclusive_speaker_diarization=_Annotation((0.0, 1.5, "A"), (1.5, 3.0, "B")),
        )


@pytest.fixture
def analyzer(monkeypatch):
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = object
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: types.SimpleNamespace(unsqueeze=lambda axis: a)
    monkeypatch.setitem(sys.modules, "pyannote", types.ModuleType("pyannote"))
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delitem(sys.modules, "core.diarize", raising=False)
    import core.diarize as module

    instance = module.DiarizationAnalyzer.__new__(module.DiarizationAnalyzer)
    instance.pipeline = _Pipeline()
    yield module, instance
    sys.modules.pop("core.diarize", None)


AUDIO = np.zeros(16000, dtype=np.float32)


def test_progress_is_reported_in_a_single_run(analyzer):
    _, instance = analyzer
    seen = []
    turns = instance.diarize(AUDIO, on_progress=lambda step, fraction: seen.append(step))
    assert instance.pipeline.runs == 1
    assert {"segmentation", "embeddings"} <= set(seen)
    assert turns == [{"start": 0.0, "end": 2.0, "speaker": "A"}, {"start": 1.0, "end": 3.0, "speaker": "B"}]


def test_a_run_stops_between_two_batches(analyzer):
    module, instance = analyzer
    with pytest.raises(module.DiarizationStopped):
        instance.diarize(AUDIO, should_stop=lambda: instance.pipeline.batches >= 2)
    assert instance.pipeline.runs == 1 and instance.pipeline.batches == 2


def test_exclusive_turns_come_along(analyzer):
    _, instance = analyzer
    extras = {}
    instance.diarize(AUDIO, extras=extras)
    assert [t["end"] for t in extras["exclusive_turns"]] == [1.5, 3.0]
