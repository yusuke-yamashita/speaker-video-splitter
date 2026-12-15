"""Configuration models, TOML loader, and lightweight `.env` loader."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomli as tomllib  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - Python 3.10 fallback if tomli missing
        tomllib = None  # type: ignore[assignment]


VALID_DEVICES = ("auto", "mps", "cuda", "cpu")
VALID_SHORT_POLICIES = ("exclude", "absorb-prev", "absorb-next", "absorb-nearest")
VALID_VIDEO_CODECS = ("libx264", "h264_videotoolbox")


@dataclass
class DiarizationConfig:
    """Configuration for pyannote.audio speaker diarization."""

    model: str = "pyannote/speaker-diarization-community-1"
    device: str = "auto"
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    exclusive: bool = False

    def validate(self) -> None:
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"device must be one of {VALID_DEVICES}, got {self.device!r}"
            )
        if self.num_speakers is not None and self.num_speakers <= 0:
            raise ValueError("num_speakers must be >= 1")
        if self.min_speakers is not None and self.min_speakers <= 0:
            raise ValueError("min_speakers must be >= 1")
        if self.max_speakers is not None and self.max_speakers <= 0:
            raise ValueError("max_speakers must be >= 1")
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers cannot be greater than max_speakers")


@dataclass
class SegmentationConfig:
    """Configuration for anti-fragmentation segment consolidation."""

    min_turn_duration: float = 0.3
    max_gap: float = 30.0
    min_duration: float = 120.0
    min_speech_ratio: float = 0.3
    short_policy: str = "exclude"
    absorb_max_gap: float = 30.0
    margin_before: float = 2.0
    margin_after: float = 2.0
    clamp_margin_overlap: bool = False

    def validate(self) -> None:
        if self.min_turn_duration < 0:
            raise ValueError("min_turn_duration must be >= 0")
        if self.max_gap < 0:
            raise ValueError("max_gap must be >= 0")
        if self.min_duration < 0:
            raise ValueError("min_duration must be >= 0")
        if not (0.0 <= self.min_speech_ratio <= 1.0):
            raise ValueError("min_speech_ratio must be between 0.0 and 1.0")
        if self.short_policy not in VALID_SHORT_POLICIES:
            raise ValueError(
                f"short_policy must be one of {VALID_SHORT_POLICIES}, "
                f"got {self.short_policy!r}"
            )
        if self.absorb_max_gap < 0:
            raise ValueError("absorb_max_gap must be >= 0")
        if self.margin_before < 0:
            raise ValueError("margin_before must be >= 0")
        if self.margin_after < 0:
            raise ValueError("margin_after must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CuttingConfig:
    """Configuration for FFmpeg video cutting."""

    reencode: bool = False
    video_codec: str = "libx264"
    crf: int = 18
    preset: str = "medium"
    videotoolbox_quality: int = 65
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    output_extension: str = ""

    def validate(self) -> None:
        if self.video_codec not in VALID_VIDEO_CODECS:
            raise ValueError(
                f"video_codec must be one of {VALID_VIDEO_CODECS}, "
                f"got {self.video_codec!r}"
            )
        if not (0 <= self.crf <= 51):
            raise ValueError("crf must be between 0 and 51")
        if not (1 <= self.videotoolbox_quality <= 100):
            raise ValueError("videotoolbox_quality must be between 1 and 100")
        if self.output_extension and not self.output_extension.startswith("."):
            self.output_extension = f".{self.output_extension}"


@dataclass
class AppConfig:
    """Top-level application configuration loaded from TOML + defaults."""

    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    cutting: CuttingConfig = field(default_factory=CuttingConfig)

    def validate(self) -> None:
        self.diarization.validate()
        self.segmentation.validate()
        self.cutting.validate()


def _apply_section(target: Any, data: dict[str, Any], section_name: str) -> None:
    valid_fields = set(target.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        unknown_list = ", ".join(sorted(unknown))
        raise ValueError(
            f"Unknown config key(s) in [{section_name}]: {unknown_list}"
        )
    for key, value in data.items():
        setattr(target, key, value)


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load AppConfig from a TOML file, or return defaults if config_path is None."""
    config = AppConfig()
    if config_path is None:
        return config

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    if tomllib is None:
        raise RuntimeError(
            "TOML support on Python 3.10 requires `tomli`. "
            "Install it with `pip install tomli`."
        )

    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Invalid TOML structure in {path}")

    known_sections = {"diarization", "segmentation", "cutting"}
    unknown_sections = set(raw.keys()) - known_sections
    if unknown_sections:
        raise ValueError(
            f"Unknown config section(s) in {path}: {', '.join(sorted(unknown_sections))}"
        )

    if "diarization" in raw:
        _apply_section(config.diarization, raw["diarization"], "diarization")
    if "segmentation" in raw:
        _apply_section(config.segmentation, raw["segmentation"], "segmentation")
    if "cutting" in raw:
        _apply_section(config.cutting, raw["cutting"], "cutting")

    config.validate()
    return config


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE entries from `.env` into `os.environ` without overwriting."""
    path = Path(".env") if env_path is None else Path(env_path)
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def resolve_hf_token(cli_token: str | None = None) -> str | None:
    """Resolve Hugging Face token from CLI argument, env vars, or `.env`."""
    if cli_token:
        return cli_token.strip()

    load_dotenv()
    for env_var in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_var)
        if value and value.strip():
            return value.strip()
    return None
