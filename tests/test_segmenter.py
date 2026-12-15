"""Unit tests for anti-fragmentation segmentation logic."""

from __future__ import annotations

import unittest

from speaker_video_splitter.config import SegmentationConfig
from speaker_video_splitter.models import RawTurn
from speaker_video_splitter.segmenter import consolidate_segments


class TestSegmenter(unittest.TestCase):
    def test_empty_turns(self) -> None:
        plan = consolidate_segments(
            [],
            SegmentationConfig(),
            source_video="demo.mp4",
            video_duration_sec=600.0,
        )
        self.assertEqual(plan.segments, [])
        self.assertEqual(plan.excluded_segments, [])
        self.assertEqual(plan.speaker_stats, [])

    def test_bridges_short_gaps_and_excludes_mc_and_questioner(self) -> None:
        """Realistic multi-speaker seminar with MC, pauses, interjections, and Q&A."""
        turns = [
            # MC intro (80s < 120s)
            RawTurn("MC", 0.0, 80.0),
            # Speaker A talk: 90..900 with a 15s demo silence, 5s MC laugh, 20s Q&A
            RawTurn("SPEAKER_A", 90.0, 300.0),
            RawTurn("SPEAKER_A", 315.0, 500.0),  # 15s gap <= 30s
            RawTurn("MC", 500.0, 505.0),  # 5s interjection inside A
            RawTurn("SPEAKER_A", 505.0, 800.0),
            RawTurn("QUESTIONER", 800.0, 820.0),  # 20s Q&A inside A
            RawTurn("SPEAKER_A", 820.0, 900.0),
            # MC transition (50s < 120s)
            RawTurn("MC", 905.0, 955.0),
            # Speaker B talk: 960..1800
            RawTurn("SPEAKER_B", 960.0, 1400.0),
            RawTurn("SPEAKER_B", 1425.0, 1800.0),  # 25s gap <= 30s
            # MC closing (90s < 120s) -> MC total across event = 225s > 120s, but never >= 120s consecutively!
            RawTurn("MC", 1805.0, 1895.0),
        ]

        cfg = SegmentationConfig(
            max_gap=30.0,
            min_duration=120.0,
            margin_before=2.0,
            margin_after=2.0,
        )
        plan = consolidate_segments(
            turns, cfg, source_video="event.mp4", video_duration_sec=1900.0
        )

        self.assertEqual(len(plan.segments), 2)

        seg1, seg2 = plan.segments
        self.assertEqual(seg1.speaker, "SPEAKER_A")
        self.assertAlmostEqual(seg1.start, 88.0, places=3)  # 90 - 2
        self.assertAlmostEqual(seg1.end, 902.0, places=3)  # 900 + 2
        self.assertEqual(seg1.absorbed_speakers, ["MC", "QUESTIONER"])

        self.assertEqual(seg2.speaker, "SPEAKER_B")
        self.assertAlmostEqual(seg2.start, 958.0, places=3)  # 960 - 2
        self.assertAlmostEqual(seg2.end, 1802.0, places=3)  # 1800 + 2

        # External MC segments (intro, transition, closing) should be excluded.
        self.assertEqual(len(plan.excluded_segments), 3)
        self.assertTrue(all(e.speaker == "MC" for e in plan.excluded_segments))

    def test_rejects_sparse_periodic_audience_interjector(self) -> None:
        """An audience member chiming in 2s every 25s has span > 120s but tiny speech_ratio."""
        turns = [RawTurn("SPEAKER_A", 0.0, 500.0)]
        for t in range(100, 301, 25):
            turns.append(RawTurn("AUDIENCE", float(t), float(t + 2)))

        cfg = SegmentationConfig(
            max_gap=30.0,
            min_duration=120.0,
            min_speech_ratio=0.3,
            margin_before=0.0,
            margin_after=0.0,
        )
        plan = consolidate_segments(turns, cfg, video_duration_sec=500.0)

        self.assertEqual(len(plan.segments), 1)
        self.assertEqual(plan.segments[0].speaker, "SPEAKER_A")
        self.assertEqual(plan.segments[0].absorbed_speakers, ["AUDIENCE"])

    def test_resolves_handoff_overlap_cleanly(self) -> None:
        """Stray remark by Speaker A shortly after Speaker B starts shouldn't steal B's talk."""
        turns = [
            RawTurn("SPEAKER_A", 10.0, 300.0),
            RawTurn("SPEAKER_B", 305.0, 320.0),
            RawTurn("SPEAKER_A", 320.0, 322.0),  # 20s after A's 300s (<= 30s)
            RawTurn("SPEAKER_B", 322.0, 620.0),
        ]

        cfg = SegmentationConfig(
            max_gap=30.0,
            min_duration=120.0,
            margin_before=0.0,
            margin_after=0.0,
        )
        plan = consolidate_segments(turns, cfg, video_duration_sec=650.0)

        self.assertEqual(len(plan.segments), 2)
        seg_a, seg_b = plan.segments
        self.assertEqual(seg_a.speaker, "SPEAKER_A")
        self.assertAlmostEqual(seg_a.start, 10.0, places=3)
        self.assertAlmostEqual(seg_a.end, 300.0, places=3)

        self.assertEqual(seg_b.speaker, "SPEAKER_B")
        self.assertAlmostEqual(seg_b.start, 305.0, places=3)
        self.assertAlmostEqual(seg_b.end, 620.0, places=3)
        self.assertLessEqual(seg_a.end, seg_b.start)

    def test_short_policy_absorb_prev_captures_trailing_qa(self) -> None:
        """With short_policy='absorb-prev', trailing Q&A (> max_gap) attaches to Speaker A."""
        turns = [
            RawTurn("MC", 0.0, 40.0),
            RawTurn("SPEAKER_A", 45.0, 300.0),
            RawTurn("QUESTIONER", 305.0, 345.0),  # 40s question (> 30s gap for A)
            RawTurn("SPEAKER_A", 346.0, 420.0),  # 74s answer (< 120s)
            RawTurn("SPEAKER_B", 460.0, 760.0),
        ]

        cfg = SegmentationConfig(
            max_gap=30.0,
            min_duration=120.0,
            short_policy="absorb-prev",
            absorb_max_gap=30.0,
            margin_before=0.0,
            margin_after=0.0,
        )
        plan = consolidate_segments(turns, cfg, video_duration_sec=800.0)

        self.assertEqual(len(plan.segments), 2)
        seg_a, seg_b = plan.segments
        self.assertEqual(seg_a.speaker, "SPEAKER_A")
        self.assertAlmostEqual(seg_a.start, 45.0, places=3)
        self.assertAlmostEqual(seg_a.end, 420.0, places=3)
        self.assertIn("QUESTIONER", seg_a.absorbed_speakers)

        self.assertEqual(seg_b.speaker, "SPEAKER_B")
        self.assertAlmostEqual(seg_b.start, 460.0, places=3)
        self.assertAlmostEqual(seg_b.end, 760.0, places=3)

        # Opening MC has no preceding main segment -> remains excluded
        self.assertEqual(len(plan.excluded_segments), 1)
        self.assertEqual(plan.excluded_segments[0].speaker, "MC")

    def test_short_policy_absorb_next_captures_intro(self) -> None:
        turns = [
            RawTurn("MC", 10.0, 50.0),
            RawTurn("SPEAKER_A", 55.0, 300.0),
        ]
        cfg = SegmentationConfig(
            max_gap=30.0,
            min_duration=120.0,
            short_policy="absorb-next",
            absorb_max_gap=30.0,
            margin_before=0.0,
            margin_after=0.0,
        )
        plan = consolidate_segments(turns, cfg, video_duration_sec=400.0)

        self.assertEqual(len(plan.segments), 1)
        self.assertAlmostEqual(plan.segments[0].start, 10.0, places=3)
        self.assertAlmostEqual(plan.segments[0].end, 300.0, places=3)
        self.assertEqual(plan.segments[0].absorbed_speakers, ["MC"])

    def test_margins_clamp_to_video_bounds_and_optional_midpoint(self) -> None:
        turns = [
            RawTurn("SPEAKER_A", 1.0, 200.0),
            RawTurn("SPEAKER_B", 202.0, 399.0),
        ]

        # Without midpoint clamping: margins give full 5s breathing room (clamped to [0, 400])
        cfg_free = SegmentationConfig(
            min_duration=120.0,
            margin_before=5.0,
            margin_after=5.0,
            clamp_margin_overlap=False,
        )
        plan_free = consolidate_segments(turns, cfg_free, video_duration_sec=400.0)
        self.assertAlmostEqual(plan_free.segments[0].start, 0.0, places=3)
        self.assertAlmostEqual(plan_free.segments[0].end, 205.0, places=3)
        self.assertAlmostEqual(plan_free.segments[1].start, 197.0, places=3)
        self.assertAlmostEqual(plan_free.segments[1].end, 400.0, places=3)

        # With midpoint clamping: boundaries meet cleanly at midpoint 201.0
        cfg_clamp = SegmentationConfig(
            min_duration=120.0,
            margin_before=5.0,
            margin_after=5.0,
            clamp_margin_overlap=True,
        )
        plan_clamp = consolidate_segments(turns, cfg_clamp, video_duration_sec=400.0)
        self.assertAlmostEqual(plan_clamp.segments[0].end, 201.0, places=3)
        self.assertAlmostEqual(plan_clamp.segments[1].start, 201.0, places=3)


if __name__ == "__main__":
    unittest.main()
