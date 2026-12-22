"""Every route that costs GPU time asks for the API key when one is set."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("ffmpeg")


@pytest.fixture
def client(monkeypatch):
    class Service:
        async def transcribe(self, **kwargs):
            return {"segments": [{"start": 0, "end": 1, "text": "bonjour"}], "duration": 1.0}

        async def get_model(self, model):
            return None

        async def unload_model(self, model):
            return True

        async def free_resources(self, unload_models=False):
            return {}

    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("api.transcriber", get_transcription_service=lambda config: Service(), TranscriptionService=Service)
    stub("core.embeddings", embedding_model_info=None, extract_embedding_from_audio=None, validate_single_speaker=None)
    for name in ("api.routers.models", "api.routers.transcriptions", "api.routers.embeddings"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("VOXHUB_API_KEY", "secret")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.routers import models, transcriptions

    app = FastAPI()
    app.include_router(models.router)
    app.include_router(transcriptions.router)
    yield TestClient(app)
    for name in ("api.routers.models", "api.routers.transcriptions", "api.routers.embeddings"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("path", [
    "/v1/audio/transcriptions", "/v1/audio/translations", "/models/load", "/models/unload", "/models/free",
])
def test_the_key_is_required_and_accepted(client, path):
    request = {"data": {"model": "whisper:turbo"}}
    if path.startswith("/v1/audio"):
        request["files"] = {"file": ("a.wav", b"RIFF", "audio/wav")}
    assert client.post(path, **request).status_code == 401
    assert client.post(path, headers={"Authorization": "Bearer wrong"}, **request).status_code == 403
    assert client.post(path, headers={"Authorization": "Bearer secret"}, **request).status_code == 200


def test_the_model_list_stays_open(client):
    assert client.get("/v1/models").status_code == 200
