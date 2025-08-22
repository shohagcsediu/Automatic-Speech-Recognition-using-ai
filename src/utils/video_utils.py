
from __future__ import annotations

import os
import io
import json
import logging
from typing import Dict, Any

from .asr_local import transcribe_local

# OpenAI new SDK (>=1.x) layout
try:
    import openai  # type: ignore
except Exception:  # pragma: no cover
    openai = None  # type: ignore


def _call_openai_api(audio_bytes: bytes, language: str | None = None) -> Dict[str, Any]:
    """
    Call OpenAI Whisper (transcriptions) and return already-verbose JSON.
    This function expects the newer OpenAI SDK. If unavailable, raises.
    """
    if openai is None:
        raise RuntimeError("openai package not installed")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    client = openai.OpenAI(api_key=api_key)  # type: ignore[attr-defined]

    # The newer audio transcription API expects a file-like object.
    # We use BytesIO and pass a name to help format detection.
    fileobj = io.BytesIO(audio_bytes)
    fileobj.name = "audio.wav"  # type: ignore[attr-defined]

    # Request verbose JSON (segments + words); exact params depend on API version.
    # We normalize later if needed.
    resp = client.audio.transcriptions.create(  # type: ignore[assignment]
        model="gpt-4o-transcribe",  # or whisper-1 depending on availability
        file=fileobj,
        # Some SDKs differ; we assume `timestamp_granularities` exists for segments/words.
        # Fallbacks should be handled or adjusted per your chosen model.
        response_format="verbose_json",
        temperature=0,
    )
    # The SDK returns a pydantic-like object; convert to dict
    if hasattr(resp, "model_dump"):
        data = resp.model_dump()
    else:
        # best-effort conversion
        data = json.loads(json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o))))

    # Ensure minimal keys we rely on exist
    data.setdefault("text", "")
    data.setdefault("segments", [])
    return data


def get_whisper_srt(f_name: str, audio_bytes: bytes, language: str | None = None) -> Dict[str, Any]:
    """
    Select provider by env (WHISPER_PROVIDER: openai|faster-whisper|auto).
    Returns OpenAI-compatible verbose_json (dict).
    """
    provider = os.getenv("WHISPER_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        return _call_openai_api(audio_bytes, language)

    if provider == "faster-whisper":
        return transcribe_local(audio_bytes, language=language)

    if provider == "auto":
        try:
            return _call_openai_api(audio_bytes, language)
        except Exception as e:
            logging.warning(f"OpenAI ASR failed, falling back to local: {e}")
            return transcribe_local(audio_bytes, language=language)

    raise ValueError(f"Unsupported WHISPER_PROVIDER={provider}")
