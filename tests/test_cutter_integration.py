"""Integration tests exercising real `ffmpeg` / `ffprobe` via CLI and modules."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from speaker_video_splitter.audio import extract_audio_wav, probe_video_duration
from speaker_video_splitter.cli import main
from speaker_video_splitter.io_utils import save_raw_diarization, save_segment_plan
from speaker_video_splitter.models import RawDiarizationData, RawTurn, Segment, SegmentPlan


def _create_synthetic_video(output_path: Path, duration_sec: int = 12) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}:sample_rate=44100",
        "-c:v",
        "libx264",
        "-g",
        "25",  # 1-second keyframe interval for predictable -c copy testing
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to synthesize test video: {res.stderr}")


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "ffmpeg and ffprobe are required for integration tests",
)
class TestFFmpegIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="splitter_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.video_path = self.tmp_dir / "seminar.mp4"
        _create_synthetic_video(self.video_path, duration_sec=12)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_probe_and_extract_audio_16k_mono_pcm(self) -> None:
        duration = probe_video_duration(self.video_path)
        self.assertIsNotNone(duration)
        assert duration is not None
        self.assertAlmostEqual(duration, 12.0, delta=0.5)

        wav_path = self.tmp_dir / "extracted.wav"
        extract_audio_wav(self.video_path, wav_path)
        self.assertTrue(wav_path.is_file())

        with wave.open(str(wav_path), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getsampwidth(), 2)
            wav_duration = wf.getnframes() / wf.getframerate()
            self.assertAlmostEqual(wav_duration, 12.0, delta=0.5)

    def test_cli_cut_stream_copy_and_reencode_and_refine(self) -> None:
        # 1. Test `refine` from raw diarization JSON
        raw = RawDiarizationData(
            source_video=str(self.video_path),
            video_duration_sec=12.0,
            model="test-model",
            device="cpu",
            turns=[
                RawTurn("MC", 0.0, 1.0),
                RawTurn("speakerA", 1.5, 5.5),
                RawTurn("山田太郎", 6.5, 10.5),
            ],
        )
        raw_path = self.tmp_dir / "segments.raw.json"
        seg_path = self.tmp_dir / "segments.json"
        save_raw_diarization(raw, raw_path)

        rc = main(
            [
                "refine",
                str(raw_path),
                "-o",
                str(seg_path),
                "--min-duration",
                "3.0",
                "--margin-before",
                "0.5",
                "--margin-after",
                "0.5",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(seg_path.is_file())

        # 2. Test `--dry-run` does not write files
        dry_dir = self.tmp_dir / "out_dry"
        rc = main(["cut", str(seg_path), "-d", str(dry_dir), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertFalse(dry_dir.exists())

        # 3. Test default `-c copy` cutting (with a disabled segment, custom title, and event+title filename)
        custom_event_name = 'Sample Conf vol.1 #1 「テストの ”考え方” を整理してみた」.mp4'
        plan = SegmentPlan(
            source_video=str(self.video_path),
            video_duration_sec=12.0,
            segments=[
                Segment(
                    1,
                    "speakerA",
                    1.0,
                    5.0,
                    title="テストの ”考え方” を整理してみた",
                    enabled=True,
                    output_filename=custom_event_name,
                ),
                Segment(2, "skippedSpeaker", 5.0, 6.0, enabled=False),
                Segment(3, "山田太郎", 6.0, 10.0, title="デモ", enabled=True),
            ],
        )
        custom_plan_path = self.tmp_dir / "edited.json"
        save_segment_plan(plan, custom_plan_path)

        copy_dir = self.tmp_dir / "out_copy"
        rc = main(["cut", str(custom_plan_path), "-d", str(copy_dir)])
        self.assertEqual(rc, 0)

        out1 = copy_dir / custom_event_name
        out2_skipped = copy_dir / "02_skippedSpeaker.mp4"
        out3 = copy_dir / "03_山田太郎_デモ.mp4"
        self.assertTrue(out1.is_file())
        self.assertFalse(out2_skipped.exists())
        self.assertTrue(out3.is_file())

        d1 = probe_video_duration(out1)
        d3 = probe_video_duration(out3)
        self.assertIsNotNone(d1)
        self.assertIsNotNone(d3)
        assert d1 is not None and d3 is not None
        self.assertAlmostEqual(d1, 4.0, delta=0.5)
        self.assertAlmostEqual(d3, 4.0, delta=0.5)

        # 4. Test `--reencode` (libx264) frame-accurate cutting
        reenc_dir = self.tmp_dir / "out_reencode"
        rc = main(
            [
                "cut",
                str(custom_plan_path),
                "-d",
                str(reenc_dir),
                "--reencode",
                "--preset",
                "ultrafast",
            ]
        )
        self.assertEqual(rc, 0)
        reenc_out1 = reenc_dir / custom_event_name
        self.assertTrue(reenc_out1.is_file())
        d1_re = probe_video_duration(reenc_out1)
        self.assertIsNotNone(d1_re)
        assert d1_re is not None
        self.assertAlmostEqual(d1_re, 4.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
