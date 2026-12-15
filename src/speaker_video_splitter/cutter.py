"""Batch FFmpeg video cutting for Step 2 (`cut`)."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .audio import check_ffmpeg_available
from .config import CuttingConfig
from .models import Segment, SegmentPlan, format_timestamp

_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_FASTSTART_EXTENSIONS = {".mp4", ".m4v", ".mov"}


@dataclass(frozen=True)
class CutResult:
    """Result for a single segment cutting operation."""

    segment: Segment
    output_path: Path
    command: list[str]
    status: str  # "written" | "skipped_exists" | "dry_run" | "failed"
    error: str = ""


def sanitize_filename_part(
    text: str, fallback: str = "speaker", *, preserve_spaces: bool = False
) -> str:
    """Sanitize a filename component while keeping Unicode (Japanese, smart quotes, etc.)."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_" if not preserve_spaces else "", text.strip())
    if preserve_spaces:
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(". ")
    else:
        cleaned = _WHITESPACE_RE.sub("_", cleaned).strip("._ ")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned


def build_output_filename(
    segment: Segment,
    *,
    total_segments: int,
    default_extension: str,
) -> str:
    """Determine the output filename for a segment (e.g. `01_SPEAKER_00.mp4`)."""
    ext = default_extension if default_extension.startswith(".") else f".{default_extension}"

    if segment.output_filename:
        # Prevent path traversal by taking only the filename component.
        # Preserve spaces so titles like `Sample Conf vol.1 #1 「...」.mp4` stay intact.
        raw_name = Path(segment.output_filename).name
        candidate = Path(raw_name)
        stem = sanitize_filename_part(
            candidate.stem,
            fallback=f"segment_{segment.index:02d}",
            preserve_spaces=True,
        )
        chosen_ext = candidate.suffix or ext
        return f"{stem}{chosen_ext}"

    width = max(2, len(str(max(1, total_segments))))
    safe_speaker = sanitize_filename_part(segment.speaker, fallback="speaker")
    parts = [f"{segment.index:0{width}d}", safe_speaker]
    if segment.title:
        parts.append(sanitize_filename_part(segment.title, fallback="talk"))
    return f"{'_'.join(parts)}{ext}"


def _deduplicate_path(path: Path, reserved: set[Path]) -> Path:
    """Ensure every segment in a batch gets a distinct output path."""
    if path not in reserved:
        reserved.add(path)
        return path
    counter = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if candidate not in reserved:
            reserved.add(candidate)
            return candidate
        counter += 1


def build_ffmpeg_cut_command(
    input_video: Path,
    output_video: Path,
    *,
    start: float,
    end: float,
    config: CuttingConfig,
    overwrite: bool = False,
) -> list[str]:
    """Construct an FFmpeg command for stream-copy (`-c copy`) or re-encoded cutting."""
    duration = end - start
    if duration <= 0:
        raise ValueError(f"Segment duration must be positive (start={start}, end={end})")

    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_video),
        "-t",
        f"{duration:.3f}",
    ]

    if config.reencode:
        if config.video_codec == "h264_videotoolbox":
            cmd.extend(
                [
                    "-c:v",
                    "h264_videotoolbox",
                    "-q:v",
                    str(config.videotoolbox_quality),
                    "-allow_sw",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-crf",
                    str(config.crf),
                    "-preset",
                    config.preset,
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        cmd.extend(
            [
                "-c:a",
                config.audio_codec,
                "-b:a",
                config.audio_bitrate,
            ]
        )
    else:
        cmd.extend(
            [
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
            ]
        )

    if output_video.suffix.lower() in _FASTSTART_EXTENSIONS:
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(output_video))
    return cmd


def cut_segments(
    plan: SegmentPlan,
    output_dir: Path,
    config: CuttingConfig,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[CutResult]:
    """Batch-cut all enabled segments from `plan` into `output_dir`."""
    config.validate()
    if not dry_run:
        check_ffmpeg_available(require_ffprobe=False)

    if not plan.source_video:
        raise ValueError(
            "元動画のパスが指定されていません。`--video <動画ファイル>` を指定してください。"
        )
    input_video = Path(plan.source_video)
    if not dry_run and not input_video.is_file():
        raise FileNotFoundError(f"元動画ファイルが見つかりません: {input_video}")

    enabled_segments = [seg for seg in plan.segments if seg.enabled]
    if not enabled_segments:
        print("[WARN] 書き出し対象 (`enabled: true`) の区間がありません。", file=sys.stderr)
        return []

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    default_ext = config.output_extension or input_video.suffix or ".mp4"
    reserved_paths: set[Path] = set()
    results: list[CutResult] = []
    total = len(enabled_segments)

    mode_label = (
        f"re-encode ({config.video_codec})"
        if config.reencode
        else "stream copy (-c copy)"
    )
    print(
        f"[INFO] 切り出し開始: {total} 件 / モード: {mode_label} / 出力先: {output_dir}",
        file=sys.stderr,
    )

    for pos, seg in enumerate(enabled_segments, start=1):
        filename = build_output_filename(
            seg,
            total_segments=max(total, seg.index),
            default_extension=default_ext,
        )
        output_path = _deduplicate_path(output_dir / filename, reserved_paths)
        cmd = build_ffmpeg_cut_command(
            input_video,
            output_path,
            start=seg.start,
            end=seg.end,
            config=config,
            overwrite=overwrite,
        )

        span_label = (
            f"{format_timestamp(seg.start)} -> {format_timestamp(seg.end)} "
            f"({seg.duration:.1f}s)"
        )

        if dry_run:
            print(
                f"  [{pos}/{total}] DRY-RUN {output_path.name}  [{span_label}]",
                file=sys.stderr,
            )
            results.append(
                CutResult(
                    segment=seg,
                    output_path=output_path,
                    command=cmd,
                    status="dry_run",
                )
            )
            continue

        if output_path.exists() and not overwrite:
            print(
                f"  [{pos}/{total}] SKIP (既存ファイルあり): {output_path.name}  "
                "(上書きするには --overwrite を指定)",
                file=sys.stderr,
            )
            results.append(
                CutResult(
                    segment=seg,
                    output_path=output_path,
                    command=cmd,
                    status="skipped_exists",
                )
            )
            continue

        print(
            f"  [{pos}/{total}] 書き出し中: {output_path.name}  [{span_label}]",
            file=sys.stderr,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}"
            print(
                f"  [ERROR] {output_path.name} の書き出しに失敗しました:\n{err_msg}",
                file=sys.stderr,
            )
            results.append(
                CutResult(
                    segment=seg,
                    output_path=output_path,
                    command=cmd,
                    status="failed",
                    error=err_msg,
                )
            )
        else:
            results.append(
                CutResult(
                    segment=seg,
                    output_path=output_path,
                    command=cmd,
                    status="written",
                )
            )

    return results
