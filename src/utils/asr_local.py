
from __future__ import annotations

import tempfile
from typing import Optional, Dict, Any, List

# Import is at module-level for easier monkeypatching in tests.
try:
    from faster_whisper import WhisperModel  # type: ignore
except Exception:  # pragma: no cover - if package missing in CI
    WhisperModel = None  # type: ignore


def _serialize_segments_to_verbose_json(segments_iter) -> Dict[str, Any]:
    """
    Convert faster-whisper segments iterator to OpenAI-compatible verbose_json.
    Expected shape:
    {
      "text": "...",
      "segments": [
        {"id": 0, "start": 0.12, "end": 1.87, "text": "...",
         "words": [{"start":..., "end":..., "word":"..."}]}
      ]
    }
    """
    result: Dict[str, Any] = {"text": "", "segments": []}
    for i, seg in enumerate(segments_iter):
        # seg has .start, .end, .text, .words
        words = []
        if getattr(seg, "words", None):
            for w in seg.words:
                if not getattr(w, "word", ""):
                    continue
                word_txt = w.word.strip()
                if not word_txt:
                    continue
                words.append({
                    "start": float(getattr(w, "start", 0.0) or 0.0),
                    "end": float(getattr(w, "end", 0.0) or 0.0),
                    "word": word_txt,
                })
        segment_obj = {
            "id": i,
            "start": float(getattr(seg, "start", 0.0) or 0.0),
            "end": float(getattr(seg, "end", 0.0) or 0.0),
            "text": (getattr(seg, "text", "") or "").strip(),
            "words": words,
        }
        result["segments"].append(segment_obj)
        if segment_obj["text"]:
            if result["text"]:
                result["text"] += " "
            result["text"] += segment_obj["text"]
    return result


def transcribe_local(audio_bytes: bytes, language: Optional[str] = None) -> Dict[str, Any]:
    """
    Transcribe audio using faster-whisper and return an OpenAI-compatible verbose_json.
    """
    if WhisperModel is None:
        raise RuntimeError(
            "faster-whisper not available. Please install it or mock in tests."
        )

    # Load a small model for CPU. Users can switch size via env if desired.
    model_size = "tiny"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    with tempfile.NamedTemporaryFile(delete=True, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        # Enable word timestamps so we can build words array
        segments_iter, _info = model.transcribe(
            tmp.name, language=language, word_timestamps=True
        )

        # Note: faster-whisper returns a generator; serialize to list first
        segments_list = list(segments_iter)

    return _serialize_segments_to_verbose_json(segments_list)
