# ASR Provider Switch (OpenAI ↔ faster-whisper) — Flask Demo

This minimal app demonstrates an **ASR provider switch** with an **OpenAI-compatible JSON output**
and a **local fallback** using `faster-whisper`. It keeps downstream code unchanged by adapting the
local output to the same `verbose_json` shape used by OpenAI.

- **Providers**: `openai`, `faster-whisper`, `auto` (OpenAI first, fallback to local)
- **Endpoint**: `POST /build_srt_file/<project_id>` — accepts an audio file, creates an SRT, and returns status.
- **Output**: Saves `outputs/<project_id>.srt` built from the ASR `segments`.

## Repo Layout

```
src/
  app.py
  utils/
    asr_local.py
    video_utils.py
tests/
  test_asr_fallback.py
dev.env
test.env
requirements.txt
outputs/           # generated SRT files here (gitignored in real repo)
```

## Quickstart

1) Create and activate a virtualenv (recommended).  
2) Install deps:
```bash
pip install -r requirements.txt
```

3) Choose a provider by env var:
```bash
# .env style
export WHISPER_PROVIDER=openai        # or faster-whisper | auto
export OPENAI_API_KEY=sk-...          # required if using openai or auto
```

4) Run the app:
```bash
python src/app.py
# POST an audio file:
curl -F "file=@/path/to/audio.wav" http://127.0.0.1:5000/build_srt_file/123
```

### Local provider (faster-whisper)
```bash
pip install faster-whisper==1.0.3  # Pin as needed
export WHISPER_PROVIDER=faster-whisper
python src/app.py
```

> **Note**: The first run may download a Whisper model. For CI/tests, we **mock** the model call.
If you see audio processing errors locally, ensure **FFmpeg** is installed and on PATH:
- FFmpeg: https://ffmpeg.org/download.html

## Tests

Run:
```bash
pytest -q
```

### What tests cover
- **Unit**: adapter output shape from a mocked faster-whisper result.  
- **Integration**: Flask test client, with `WHISPER_PROVIDER` set to `faster-whisper` and `auto`—
  we monkeypatch `transcribe_local` and (for `auto`) force OpenAI path to fail to assert fallback.

## Security & Hygiene
- No keys committed. Use env files or your secret manager.
