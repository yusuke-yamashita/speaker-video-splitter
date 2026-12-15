"""Reading and writing `segments.json`, `segments.csv`, and `segments.raw.json`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .models import (
    ExcludedSegment,
    RawDiarizationData,
    RawTurn,
    Segment,
    SegmentPlan,
    SpeakerStats,
    format_timestamp,
    parse_timestamp,
)

SCHEMA_VERSION = 1

CSV_FIELDNAMES = [
    "index",
    "enabled",
    "speaker",
    "title",
    "start",
    "end",
    "duration_sec",
    "speech_duration_sec",
    "output_filename",
    "note",
]


def save_raw_diarization(data: RawDiarizationData, path: Path) -> None:
    """Persist raw diarization turns to JSON for fast offline re-segmentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "type": "raw_diarization",
        "source_video": data.source_video,
        "video_duration_sec": (
            round(data.video_duration_sec, 3)
            if data.video_duration_sec is not None
            else None
        ),
        "model": data.model,
        "device": data.device,
        "turns": [
            {
                "speaker": t.speaker,
                "start": round(t.start, 3),
                "end": round(t.end, 3),
            }
            for t in data.turns
        ],
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_raw_diarization(path: Path) -> RawDiarizationData:
    """Load raw diarization JSON previously written by `analyze`."""
    if not path.is_file():
        raise FileNotFoundError(f"Raw diarization file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if "turns" not in payload or not isinstance(payload["turns"], list):
        raise ValueError(f"Invalid raw diarization JSON (missing 'turns'): {path}")

    turns: list[RawTurn] = []
    for idx, item in enumerate(payload["turns"]):
        try:
            speaker = str(item["speaker"])
            start = parse_timestamp(item["start"])
            end = parse_timestamp(item["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid turn entry at index {idx} in {path}: {exc}"
            ) from exc
        if end > start:
            turns.append(RawTurn(speaker=speaker, start=start, end=end))

    duration_raw = payload.get("video_duration_sec")
    video_duration = float(duration_raw) if duration_raw is not None else None
    return RawDiarizationData(
        source_video=str(payload.get("source_video", "")),
        video_duration_sec=video_duration,
        model=str(payload.get("model", "")),
        device=str(payload.get("device", "")),
        turns=turns,
    )


def save_segment_plan(plan: SegmentPlan, path: Path) -> None:
    """Write a SegmentPlan as `.json` (default) or `.csv` depending on extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        _save_segment_plan_csv(plan, path)
    else:
        _save_segment_plan_json(plan, path)


def _save_segment_plan_json(plan: SegmentPlan, path: Path) -> None:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_video": plan.source_video,
        "video_duration": (
            format_timestamp(plan.video_duration_sec)
            if plan.video_duration_sec is not None
            else None
        ),
        "video_duration_sec": (
            round(plan.video_duration_sec, 3)
            if plan.video_duration_sec is not None
            else None
        ),
        "segmentation_params": plan.segmentation_params,
        "segments": [
            {
                "index": seg.index,
                "enabled": seg.enabled,
                "speaker": seg.speaker,
                "title": seg.title,
                "start": format_timestamp(seg.start),
                "end": format_timestamp(seg.end),
                "duration_sec": round(seg.duration, 3),
                "speech_duration_sec": round(seg.speech_duration, 3),
                "output_filename": seg.output_filename,
                "absorbed_speakers": seg.absorbed_speakers,
                "note": seg.note,
            }
            for seg in plan.segments
        ],
        "excluded_segments": [
            {
                "speaker": exc.speaker,
                "start": format_timestamp(exc.start),
                "end": format_timestamp(exc.end),
                "duration_sec": round(exc.duration, 3),
                "speech_duration_sec": round(exc.speech_duration, 3),
                "reason": exc.reason,
            }
            for exc in plan.excluded_segments
        ],
        "speaker_stats": [
            {
                "speaker": st.speaker,
                "total_speech_sec": round(st.total_speech_sec, 3),
                "turn_count": st.turn_count,
                "first_seen": format_timestamp(st.first_seen),
                "last_seen": format_timestamp(st.last_seen),
            }
            for st in plan.speaker_stats
        ],
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _save_segment_plan_csv(plan: SegmentPlan, path: Path) -> None:
    # UTF-8 with BOM opens cleanly in Excel/Numbers on macOS for Japanese text.
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for seg in plan.segments:
            writer.writerow(
                {
                    "index": seg.index,
                    "enabled": "true" if seg.enabled else "false",
                    "speaker": seg.speaker,
                    "title": seg.title,
                    "start": format_timestamp(seg.start),
                    "end": format_timestamp(seg.end),
                    "duration_sec": f"{seg.duration:.3f}",
                    "speech_duration_sec": f"{seg.speech_duration:.3f}",
                    "output_filename": seg.output_filename or "",
                    "note": seg.note,
                }
            )


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "on"):
        return True
    if text in ("false", "0", "no", "n", "off", ""):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def load_segment_plan(
    path: Path, video_override: Path | None = None
) -> SegmentPlan:
    """Load an edited `.json` or `.csv` segment plan for Step 2 (`cut`)."""
    if not path.is_file():
        raise FileNotFoundError(f"Segment file not found: {path}")

    if path.suffix.lower() == ".csv":
        plan = _load_segment_plan_csv(path)
    else:
        plan = _load_segment_plan_json(path)

    if video_override is not None:
        plan.source_video = str(video_override)

    _validate_segment_plan(plan, path)
    return plan


def _load_segment_plan_json(path: Path) -> SegmentPlan:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "segments" not in payload:
        raise ValueError(f"Invalid segment JSON (missing 'segments'): {path}")

    segments: list[Segment] = []
    for pos, raw in enumerate(payload["segments"], start=1):
        try:
            start_raw = raw["start"] if "start" in raw else raw["start_sec"]
            end_raw = raw["end"] if "end" in raw else raw["end_sec"]
            start = parse_timestamp(start_raw)
            end = parse_timestamp(end_raw)
            index = int(raw.get("index", pos))
            speaker = str(raw.get("speaker", f"speaker_{pos:02d}")).strip()
            title = str(raw.get("title") or "").strip()
            enabled = _parse_bool(raw.get("enabled", True), default=True)
            output_filename_raw = raw.get("output_filename")
            output_filename = (
                str(output_filename_raw).strip()
                if output_filename_raw not in (None, "")
                else None
            )
            speech_dur = float(raw.get("speech_duration_sec", 0.0) or 0.0)
            absorbed = [str(s) for s in (raw.get("absorbed_speakers") or [])]
            note = str(raw.get("note") or "")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid segment entry #{pos} in {path}: {exc}"
            ) from exc

        segments.append(
            Segment(
                index=index,
                speaker=speaker or f"speaker_{pos:02d}",
                start=start,
                end=end,
                speech_duration=speech_dur,
                title=title,
                enabled=enabled,
                output_filename=output_filename,
                absorbed_speakers=absorbed,
                note=note,
            )
        )

    duration_raw = payload.get("video_duration_sec")
    video_duration = float(duration_raw) if duration_raw is not None else None
    return SegmentPlan(
        source_video=str(payload.get("source_video") or ""),
        video_duration_sec=video_duration,
        segments=segments,
        segmentation_params=dict(payload.get("segmentation_params") or {}),
    )


def _load_segment_plan_csv(path: Path) -> SegmentPlan:
    segments: list[Segment] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV file: {path}")
        required = {"start", "end"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV file {path} is missing required column(s): {', '.join(sorted(missing))}"
            )

        for pos, row in enumerate(reader, start=1):
            if not any((v or "").strip() for v in row.values()):
                continue
            try:
                start = parse_timestamp(row["start"])
                end = parse_timestamp(row["end"])
                index_raw = (row.get("index") or "").strip()
                index = int(index_raw) if index_raw else pos
                speaker = (row.get("speaker") or "").strip() or f"speaker_{pos:02d}"
                title = (row.get("title") or "").strip()
                enabled_raw = row.get("enabled")
                enabled = (
                    _parse_bool(enabled_raw, default=True)
                    if enabled_raw is not None and enabled_raw.strip() != ""
                    else True
                )
                output_filename = (row.get("output_filename") or "").strip() or None
                speech_raw = (row.get("speech_duration_sec") or "").strip()
                speech_dur = float(speech_raw) if speech_raw else 0.0
                note = (row.get("note") or "").strip()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid CSV row #{pos} in {path}: {exc}"
                ) from exc

            segments.append(
                Segment(
                    index=index,
                    speaker=speaker,
                    start=start,
                    end=end,
                    speech_duration=speech_dur,
                    title=title,
                    enabled=enabled,
                    output_filename=output_filename,
                    note=note,
                )
            )

    return SegmentPlan(
        source_video="",
        video_duration_sec=None,
        segments=segments,
    )


def _validate_segment_plan(plan: SegmentPlan, path: Path) -> None:
    for seg in plan.segments:
        if not seg.enabled:
            continue
        if seg.end <= seg.start:
            raise ValueError(
                f"Segment #{seg.index} ({seg.speaker}) in {path} has "
                f"end ({format_timestamp(seg.end)}) <= start ({format_timestamp(seg.start)})"
            )
