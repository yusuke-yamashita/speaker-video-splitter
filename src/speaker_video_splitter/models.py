"""Core data models and timestamp formatting/parsing utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def format_timestamp(seconds: float) -> str:
    """Format seconds as `HH:MM:SS.mmm` without rounding-overflow edge cases."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    total_sec, ms = divmod(total_ms, 1000)
    minutes, sec = divmod(total_sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}"


def parse_timestamp(value: str | int | float) -> float:
    """Parse `HH:MM:SS(.mmm)`, `MM:SS(.mmm)`, or raw seconds into float seconds."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid timestamp value: {value!r}")
    if isinstance(value, (int, float)):
        result = float(value)
        if result < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value!r}")
        return result

    text = str(value).strip()
    if not text:
        raise ValueError("Timestamp cannot be empty")

    if ":" not in text:
        try:
            result = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp format: {value!r}") from exc
        if result < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value!r}")
        return result

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid timestamp format: {value!r}")

    try:
        if len(parts) == 2:
            hours = 0
            minutes = int(parts[0])
            seconds = float(parts[1])
        else:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp format: {value!r}") from exc

    if hours < 0 or minutes < 0 or seconds < 0:
        raise ValueError(f"Timestamp components must be non-negative: {value!r}")
    if minutes >= 60 or seconds >= 60.0:
        raise ValueError(
            f"Minutes and seconds must be < 60 in colon-separated timestamp: {value!r}"
        )

    return hours * 3600.0 + minutes * 60.0 + seconds


@dataclass(frozen=True)
class RawTurn:
    """A single raw speaker diarization turn."""

    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class Segment:
    """A consolidated presenter segment ready for review and video cutting."""

    index: int
    speaker: str
    start: float
    end: float
    speech_duration: float = 0.0
    title: str = ""
    enabled: bool = True
    output_filename: str | None = None
    absorbed_speakers: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class ExcludedSegment:
    """A candidate speaker block excluded as MC, questioner, or short interjection."""

    speaker: str
    start: float
    end: float
    speech_duration: float
    reason: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class SpeakerStats:
    """Aggregated speaking statistics per speaker across the entire video."""

    speaker: str
    total_speech_sec: float
    turn_count: int
    first_seen: float
    last_seen: float


@dataclass
class RawDiarizationData:
    """Raw output of Step 1 diarization, persisted so thresholds can be re-tuned offline."""

    source_video: str
    video_duration_sec: float | None
    model: str
    device: str
    turns: list[RawTurn]


@dataclass
class SegmentPlan:
    """Complete Step 1 output / Step 2 input describing segments to cut."""

    source_video: str
    video_duration_sec: float | None
    segments: list[Segment]
    excluded_segments: list[ExcludedSegment] = field(default_factory=list)
    speaker_stats: list[SpeakerStats] = field(default_factory=list)
    segmentation_params: dict[str, Any] = field(default_factory=dict)
