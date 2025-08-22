
import os
import io
import json
import types
import pytest

# Ensure app imports see test-time env
os.environ["FLASK_ENV"] = "testing"

from src.app import app, MEDIA_SRT_CREATED  # noqa: E402


def make_dummy_verbose():
    return {
        "text": "hello world",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "hello world",
             "words": [{"start": 0.0, "end": 0.5, "word": "hello"},
                       {"start": 0.5, "end": 1.0, "word": "world"}]}
        ]
    }


def test_adapter_output_shape(monkeypatch):
    # Import here to allow monkeypatch to hook module attributes
    import src.utils.asr_local as asr_local

    # Mock classes returned by faster-whisper
    class MockWord:
        def __init__(self, start, end, word):
            self.start = start
            self.end = end
            self.word = word

    class MockSeg:
        def __init__(self):
            self.start = 0.0
            self.end = 1.0
            self.text = "hello"
            self.words = [MockWord(0.0, 0.5, "hello")]

    def mock_transcribe(self, path, language=None, word_timestamps=True):
        # Return iter of segments and dummy info
        return iter([MockSeg()]), {"language": "en"}

    # Fake WhisperModel with transcribe method
    class MockWhisperModel:
        def __init__(self, *a, **k): pass
        def transcribe(self, *a, **k): return mock_transcribe(self, *a, **k)

    monkeypatch.setattr(asr_local, "WhisperModel", MockWhisperModel)

    out = asr_local.transcribe_local(b"fake-audio", language="en")
    assert "text" in out and isinstance(out["text"], str)
    assert "segments" in out and isinstance(out["segments"], list)
    seg0 = out["segments"][0]
    assert set(["id", "start", "end", "text", "words"]).issubset(seg0.keys())
    assert isinstance(seg0["words"], list)
    assert out["text"] != ""


def test_build_srt_with_local_asr(monkeypatch, tmp_path):
    # Ensure provider is local
    monkeypatch.setenv("WHISPER_PROVIDER", "faster-whisper")

    # Monkeypatch local transcriber to avoid model download
    import src.utils.asr_local as asr_local
    monkeypatch.setattr(asr_local, "transcribe_local", lambda *a, **k: make_dummy_verbose())

    client = app.test_client()
    # Send a tiny "audio" payload via form
    data = {"file": (io.BytesIO(b"fake-bytes"), "test.wav")}
    resp = client.post("/build_srt_file/123", data=data, content_type="multipart/form-data")

    assert resp.status_code == 200
    payload = json.loads(resp.data)
    assert payload["status"] == MEDIA_SRT_CREATED
    # Check output file path is returned
    assert payload["output"].endswith("123.srt")


def test_auto_fallback_when_openai_fails(monkeypatch):
    monkeypatch.setenv("WHISPER_PROVIDER", "auto")

    # Force OpenAI path to raise
    import src.utils.video_utils as vu
    monkeypatch.setattr(vu, "_call_openai_api", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rate limited")))

    # Return a valid local transcript
    import src.utils.asr_local as asr_local
    monkeypatch.setattr(asr_local, "transcribe_local", lambda *a, **k: make_dummy_verbose())

    client = app.test_client()
    data = {"file": (io.BytesIO(b"fake-bytes"), "test.wav")}
    resp = client.post("/build_srt_file/abc", data=data, content_type="multipart/form-data")

    assert resp.status_code == 200
    payload = json.loads(resp.data)
    assert payload["status"] == MEDIA_SRT_CREATED
    assert payload["output"].endswith("abc.srt")
