"""Unit tests for timestamps, JSON/CSV I/O, TOML config, and pyannote output adapters."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from speaker_video_splitter.config import load_config, load_dotenv, resolve_hf_token
from speaker_video_splitter.diarizer import _extract_turns
from speaker_video_splitter.io_utils import (
    load_raw_diarization,
    load_segment_plan,
    save_raw_diarization,
    save_segment_plan,
)
from speaker_video_splitter.models import (
    RawDiarizationData,
    RawTurn,
    Segment,
    SegmentPlan,
    format_timestamp,
    parse_timestamp,
)


class TestTimestamps(unittest.TestCase):
    def test_format_timestamp_rounding_edge_cases(self) -> None:
        self.assertEqual(format_timestamp(0.0), "00:00:00.000")
        self.assertEqual(format_timestamp(-3.0), "00:00:00.000")
        self.assertEqual(format_timestamp(59.9999), "00:01:00.000")
        self.assertEqual(format_timestamp(3725.5), "01:02:05.500")

    def test_parse_timestamp_formats(self) -> None:
        self.assertAlmostEqual(parse_timestamp(125.5), 125.5)
        self.assertAlmostEqual(parse_timestamp("125.5"), 125.5)
        self.assertAlmostEqual(parse_timestamp("02:05.500"), 125.5)
        self.assertAlmostEqual(parse_timestamp("01:02:05.500"), 3725.5)
        with self.assertRaises(ValueError):
            parse_timestamp(-1.0)
        with self.assertRaises(ValueError):
            parse_timestamp("00:65:00")
        with self.assertRaises(ValueError):
            parse_timestamp("not-a-time")


class TestConfigAndDotenv(unittest.TestCase):
    def test_load_example_toml_config(self) -> None:
        example_toml = Path(__file__).resolve().parents[1] / "config.example.toml"
        cfg = load_config(example_toml)
        self.assertEqual(cfg.diarization.device, "auto")
        self.assertEqual(cfg.segmentation.max_gap, 30.0)
        self.assertEqual(cfg.segmentation.min_duration, 120.0)
        self.assertFalse(cfg.cutting.reencode)

    def test_unknown_config_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.toml"
            bad.write_text("[segmentation]\nunknown_key = 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad)

    def test_dotenv_loading_without_overwriting_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nTEST_SPLITTER_KEY="from_dotenv"\nexport TEST_SPLITTER_2=val2\n',
                encoding="utf-8",
            )
            os.environ.pop("TEST_SPLITTER_KEY", None)
            os.environ["TEST_SPLITTER_2"] = "already_set"
            try:
                load_dotenv(env_file)
                self.assertEqual(os.environ.get("TEST_SPLITTER_KEY"), "from_dotenv")
                self.assertEqual(os.environ.get("TEST_SPLITTER_2"), "already_set")
                self.assertEqual(resolve_hf_token("cli_tok"), "cli_tok")
            finally:
                os.environ.pop("TEST_SPLITTER_KEY", None)
                os.environ.pop("TEST_SPLITTER_2", None)


class TestSegmentIO(unittest.TestCase):
    def test_json_roundtrip_and_flexible_user_edits(self) -> None:
        plan = SegmentPlan(
            source_video="/tmp/event.mp4",
            video_duration_sec=1800.0,
            segments=[
                Segment(1, "SPEAKER_00", 10.0, 300.0, speech_duration=260.0),
                Segment(2, "SPEAKER_01", 320.0, 700.0, speech_duration=350.0, title="基調講演"),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "segments.json"
            save_segment_plan(plan, json_path)

            # Simulate user editing timestamps in mixed formats and disabling segment 2
            data = json.loads(json_path.read_text(encoding="utf-8"))
            data["segments"][0]["speaker"] = "山田太郎"
            data["segments"][0]["start"] = "00:15"
            data["segments"][0]["end"] = 305.5
            data["segments"][1]["enabled"] = False
            json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

            loaded = load_segment_plan(json_path)
            self.assertEqual(loaded.source_video, "/tmp/event.mp4")
            self.assertEqual(loaded.segments[0].speaker, "山田太郎")
            self.assertAlmostEqual(loaded.segments[0].start, 15.0)
            self.assertAlmostEqual(loaded.segments[0].end, 305.5)
            self.assertTrue(loaded.segments[0].enabled)
            self.assertFalse(loaded.segments[1].enabled)

    def test_csv_roundtrip_with_japanese_and_video_override(self) -> None:
        plan = SegmentPlan(
            source_video="/tmp/event.mp4",
            video_duration_sec=1800.0,
            segments=[
                Segment(1, "田中花子", 60.0, 240.0, title="ライトニングトーク"),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "segments.csv"
            save_segment_plan(plan, csv_path)

            loaded = load_segment_plan(csv_path, video_override=Path("/tmp/override.mp4"))
            self.assertEqual(loaded.source_video, "/tmp/override.mp4")
            self.assertEqual(len(loaded.segments), 1)
            self.assertEqual(loaded.segments[0].speaker, "田中花子")
            self.assertEqual(loaded.segments[0].title, "ライトニングトーク")
            self.assertAlmostEqual(loaded.segments[0].start, 60.0)
            self.assertAlmostEqual(loaded.segments[0].end, 240.0)

    def test_raw_diarization_roundtrip(self) -> None:
        raw = RawDiarizationData(
            source_video="/tmp/video.mp4",
            video_duration_sec=120.5,
            model="pyannote/speaker-diarization-community-1",
            device="mps",
            turns=[RawTurn("SPEAKER_00", 1.2, 50.4), RawTurn("SPEAKER_01", 52.0, 118.0)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "segments.raw.json"
            save_raw_diarization(raw, raw_path)
            loaded = load_raw_diarization(raw_path)
            self.assertEqual(loaded.source_video, "/tmp/video.mp4")
            self.assertEqual(len(loaded.turns), 2)
            self.assertAlmostEqual(loaded.turns[1].end, 118.0)


class TestPyannoteAdapters(unittest.TestCase):
    def test_extract_turns_pyannote_v3_annotation(self) -> None:
        class FakeAnnotationV3:
            def itertracks(self, yield_label: bool = False):
                assert yield_label
                yield (SimpleNamespace(start=5.0, end=12.0), "A", "SPEAKER_01")
                yield (SimpleNamespace(start=0.5, end=4.5), "B", "SPEAKER_00")

        turns = _extract_turns(FakeAnnotationV3())
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].speaker, "SPEAKER_00")
        self.assertEqual(turns[1].speaker, "SPEAKER_01")

    def test_extract_turns_pyannote_v4_diarize_output(self) -> None:
        class FakeDiarizeOutputV4:
            speaker_diarization = [
                (SimpleNamespace(start=1.0, end=10.0), "SPEAKER_00"),
                (SimpleNamespace(start=12.0, end=25.0), "SPEAKER_01"),
            ]
            exclusive_speaker_diarization = [
                (SimpleNamespace(start=1.0, end=9.5), "SPEAKER_00"),
            ]

        normal = _extract_turns(FakeDiarizeOutputV4(), exclusive=False)
        self.assertEqual(len(normal), 2)

        exclusive = _extract_turns(FakeDiarizeOutputV4(), exclusive=True)
        self.assertEqual(len(exclusive), 1)
        self.assertAlmostEqual(exclusive[0].end, 9.5)


if __name__ == "__main__":
    unittest.main()
