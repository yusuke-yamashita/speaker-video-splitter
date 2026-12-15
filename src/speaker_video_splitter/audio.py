"""FFmpeg / FFprobe helpers for video probing and audio extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class FFmpegNotFoundError(RuntimeError):
    """Raised when `ffmpeg` or `ffprobe` is not installed on PATH."""


def check_ffmpeg_available(require_ffprobe: bool = True) -> None:
    """Verify `ffmpeg` (and optionally `ffprobe`) exist on PATH."""
    if shutil.which("ffmpeg") is None:
        raise FFmpegNotFoundError(
            "`ffmpeg` が見つかりません。macOS の場合は `brew install ffmpeg` でインストールしてください。"
        )
    if require_ffprobe and shutil.which("ffprobe") is None:
        raise FFmpegNotFoundError(
            "`ffprobe` が見つかりません。macOS の場合は `brew install ffmpeg` でインストールしてください。"
        )


def probe_video_duration(video_path: Path) -> float | None:
    """Return total duration of `video_path` in seconds using `ffprobe`."""
    check_ffmpeg_available(require_ffprobe=True)
    if not video_path.is_file():
        raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe による動画情報の取得に失敗しました ({video_path}):\n{result.stderr.strip()}"
        )

    text = result.stdout.strip()
    if not text or text == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 16000,
) -> Path:
    """Extract 16 kHz mono 16-bit PCM WAV audio from a video file via `ffmpeg`."""
    check_ffmpeg_available(require_ffprobe=False)
    if not video_path.is_file():
        raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg による音声抽出に失敗しました ({video_path}):\n{result.stderr.strip()}"
        )
    return output_wav
