"""VOXHUB_IDLE_FREE_SECONDS: the auxiliary models are freed after that long
without a request, not while requests keep coming."""
import asyncio

from test_fast_path import _run, service  # noqa: F401  (the service with stubbed models)


def _clock(service, monkeypatch, start=1000.0):
    """Freeze the wall clock of the service; returns the list holding it."""
    import api.transcriber as transcriber

    now = [start]
    monkeypatch.setattr(transcriber.time, "time", lambda: now[0])
    service.config.idle_free_seconds = 60
    service._last_activity = start
    freed = []

    async def free_resources():
        freed.append(now[0])

    service.free_resources = free_resources
    return now, freed


def test_a_request_restarts_the_idle_clock(service, monkeypatch):
    now, freed = _clock(service, monkeypatch)

    now[0] = 1030.0
    _run(service, diarize=False)  # a short request, between two checks

    # 70 s after start-up but only 40 s after the request: nothing is freed
    now[0] = 1070.0
    asyncio.run(service._idle_free_check())
    assert freed == []

    # 65 s after the request
    now[0] = 1095.0
    asyncio.run(service._idle_free_check())
    assert freed == [1095.0]


def test_the_clock_counts_from_the_end_of_a_request(service, monkeypatch):
    now, freed = _clock(service, monkeypatch)
    real_detect = service._chunk_vad.detect

    def slow_detect(audio, sampling_rate=16000):
        now[0] += 50.0  # the request lasts 50 s
        return real_detect(audio, sampling_rate)

    service._chunk_vad.detect = slow_detect
    _run(service, diarize=False)
    assert service._last_activity == 1050.0

    now[0] = 1100.0  # 100 s after it began, 50 s after it ended
    asyncio.run(service._idle_free_check())
    assert freed == []


def test_nothing_to_free_means_nothing_is_done(service, monkeypatch):
    now, freed = _clock(service, monkeypatch)
    service._aligner = service._lang_detector = None

    now[0] = 5000.0
    asyncio.run(service._idle_free_check())
    assert freed == []


def test_off_by_default(service, monkeypatch):
    now, freed = _clock(service, monkeypatch)
    service.config.idle_free_seconds = 0

    now[0] = 5000.0
    asyncio.run(service._idle_free_check())
    assert freed == []
