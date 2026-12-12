"""Benchmark coverage for repeatable Cohere transcript modes."""
import json

from bench import run_bench


def test_bench_runs_both_transcript_modes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "sample.wav").write_bytes(b"not-audio")
    (data / "sample.txt").write_text("bonjour test", encoding="utf-8")
    calls = []

    def fake_post(api, api_key, audio_path, form):
        calls.append(form)
        return {
            "text": "bonjour test",
            "duration": 2.0,
            "pipeline": "wordalign",
            "transcript_mode": form["transcript_mode"],
            "segments": [],
        }

    monkeypatch.setattr(run_bench, "_post", fake_post)
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_bench.py", "--data", str(data), "--out", str(out),
            "--pipeline", "wordalign", "--model", "cohere:transcribe-2.0",
            "--transcript-mode", "verbatim", "--transcript-mode", "clean",
        ],
    )

    assert run_bench.main() == 0
    assert [call["transcript_mode"] for call in calls] == ["verbatim", "clean"]
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert [row["transcript_mode"] for row in rows] == ["verbatim", "clean"]
    assert all(row["wer"] == 0.0 for row in rows)
    assert (out / "sample.wordalign.cohere_transcribe-2.0.verbatim.json").exists()
    assert (out / "sample.wordalign.cohere_transcribe-2.0.clean.json").exists()
