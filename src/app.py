
from __future__ import annotations

import os
import json
from typing import Dict, Any
from flask import Flask, request, jsonify
from utils.video_utils import get_whisper_srt

app = Flask(__name__)

# Simulated project status constants (stand-in for DB enums)
MEDIA_SRT_CREATED = "MEDIA_SRT_CREATED"

def _format_ts(seconds: float) -> str:
    # Convert seconds (float) to SRT timestamp "HH:MM:SS,mmm"
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def verbose_json_to_srt(vjson: Dict[str, Any]) -> str:
    lines = []
    for idx, seg in enumerate(vjson.get("segments", []), start=1):
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = seg.get("text", "").strip()
        if not text:
            continue
        lines.append(str(idx))
        lines.append(f"{_format_ts(start)} --> {_format_ts(end)}")
        lines.append(text)
        lines.append("")  # blank line between cues
    return "\n".join(lines).strip() + "\n"

@app.post("/build_srt_file/<project_id>")
def build_srt_file(project_id: str):
    """
    Accepts form-data with an audio file under key 'file'.
    Builds SRT using chosen ASR provider and returns success JSON.
    """
    if "file" not in request.files and "file" not in request.form:
        return jsonify({"message": "file not provided"}), 400

    # Handle either file upload or raw bytes in form (for tests)
    if "file" in request.files:
        file = request.files["file"]
        audio_bytes = file.read()
    else:
        # test helper path
        audio_bytes = request.form["file"].encode("utf-8")

    # Call whisper path
    verbose = get_whisper_srt(f_name=str(project_id), audio_bytes=audio_bytes)

    # Build SRT
    srt_text = verbose_json_to_srt(verbose)

    # Save to outputs/<project_id>.srt
    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "outputs")
    out_dir = os.path.normpath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{project_id}.srt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(srt_text)

    # Simulated project status progression
    return jsonify({
        "message": "SRT created successfully",
        "project_id": project_id,
        "status": "MEDIA_SRT_CREATED",
        "output": f"outputs/{project_id}.srt"
    }), 200

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
