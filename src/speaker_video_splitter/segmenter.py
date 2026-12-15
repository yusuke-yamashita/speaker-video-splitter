"""Anti-fragmentation speaker segmentation logic.

Transforms raw pyannote.audio diarization turns into clean presenter segments by:
1. Dropping micro-noise turns and merging overlapping same-speaker turns.
2. Bridging short gaps (pauses, interjections, brief Q&A) for the same speaker.
3. Filtering out short/non-presenter blocks (MCs, brief questioners, sparse interjectors).
4. Resolving handoff overlaps between consecutive main presenters cleanly.
5. Applying configurable short-segment policies (`exclude` or `absorb-*`) and cut margins.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .config import SegmentationConfig
from .models import (
    ExcludedSegment,
    RawTurn,
    Segment,
    SegmentPlan,
    SpeakerStats,
)


@dataclass
class _CandidateBlock:
    """Internal working representation of a merged same-speaker block."""

    speaker: str
    turns: list[tuple[float, float]]
    absorbed_speakers: set[str] = field(default_factory=set)
    start_override: float | None = None
    end_override: float | None = None

    @property
    def start(self) -> float:
        if self.start_override is not None:
            return self.start_override
        return self.turns[0][0]

    @property
    def end(self) -> float:
        if self.end_override is not None:
            return self.end_override
        return self.turns[-1][1]

    @property
    def span(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def speech_duration(self) -> float:
        return sum(max(0.0, e - s) for s, e in self.turns)

    @property
    def speech_ratio(self) -> float:
        if self.span <= 0:
            return 0.0
        return min(1.0, self.speech_duration / self.span)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _speech_in_window(
    turns: list[tuple[float, float]], win_start: float, win_end: float
) -> float:
    """Total duration of merged `turns` falling inside `[win_start, win_end]`."""
    if win_end <= win_start:
        return 0.0
    total = 0.0
    for s, e in turns:
        if e <= win_start:
            continue
        if s >= win_end:
            break
        overlap_s = max(s, win_start)
        overlap_e = min(e, win_end)
        if overlap_e > overlap_s:
            total += overlap_e - overlap_s
    return total


def _compute_speaker_stats(turns: list[RawTurn]) -> list[SpeakerStats]:
    by_speaker: dict[str, list[tuple[float, float]]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for turn in turns:
        if turn.end > turn.start:
            by_speaker[turn.speaker].append((turn.start, turn.end))
            counts[turn.speaker] += 1

    stats: list[SpeakerStats] = []
    for speaker, intervals in by_speaker.items():
        merged = _merge_intervals(intervals)
        total_speech = sum(e - s for s, e in merged)
        stats.append(
            SpeakerStats(
                speaker=speaker,
                total_speech_sec=total_speech,
                turn_count=counts[speaker],
                first_seen=merged[0][0],
                last_seen=merged[-1][1],
            )
        )
    stats.sort(key=lambda item: (-item.total_speech_sec, item.first_seen))
    return stats


def _build_candidate_blocks(
    turns: list[RawTurn], config: SegmentationConfig
) -> list[_CandidateBlock]:
    """Group turns per speaker, drop micro-noise, and bridge gaps <= max_gap."""
    by_speaker: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for turn in turns:
        if turn.end <= turn.start:
            continue
        if turn.duration < config.min_turn_duration:
            continue
        by_speaker[turn.speaker].append((turn.start, turn.end))

    blocks: list[_CandidateBlock] = []
    for speaker, raw_intervals in by_speaker.items():
        merged_turns = _merge_intervals(raw_intervals)
        if not merged_turns:
            continue
        current: list[tuple[float, float]] = [merged_turns[0]]
        for start, end in merged_turns[1:]:
            gap = start - current[-1][1]
            if gap <= config.max_gap:
                current.append((start, end))
            else:
                blocks.append(_CandidateBlock(speaker=speaker, turns=current))
                current = [(start, end)]
        blocks.append(_CandidateBlock(speaker=speaker, turns=current))

    blocks.sort(key=lambda b: (b.start, b.end, b.speaker))
    return blocks


def _classify_block(
    block: _CandidateBlock, config: SegmentationConfig
) -> tuple[bool, str]:
    """Return `(is_main_presenter, exclusion_reason)`."""
    if block.span < config.min_duration:
        return (
            False,
            f"duration {block.span:.1f}s < min_duration {config.min_duration:.1f}s",
        )
    if block.speech_ratio < config.min_speech_ratio:
        return (
            False,
            f"speech_ratio {block.speech_ratio:.2f} < min_speech_ratio {config.min_speech_ratio:.2f}",
        )
    return (True, "")


def _clip_turns_before(
    turns: list[tuple[float, float]], cutoff: float
) -> list[tuple[float, float]]:
    clipped: list[tuple[float, float]] = []
    for s, e in turns:
        if s >= cutoff:
            break
        new_e = min(e, cutoff)
        if new_e > s:
            clipped.append((s, new_e))
    return clipped


def _clip_turns_after(
    turns: list[tuple[float, float]], cutoff: float
) -> list[tuple[float, float]]:
    clipped: list[tuple[float, float]] = []
    for s, e in turns:
        if e <= cutoff:
            continue
        new_s = max(s, cutoff)
        if e > new_s:
            clipped.append((new_s, e))
    return clipped


def _find_optimal_split(
    left: _CandidateBlock, right: _CandidateBlock, ov_start: float, ov_end: float
) -> float:
    """Find split time `t` in `[ov_start, ov_end]` maximizing correctly assigned speech."""
    candidates: set[float] = {ov_start, ov_end}
    for s, e in left.turns:
        if ov_start <= s <= ov_end:
            candidates.add(s)
        if ov_start <= e <= ov_end:
            candidates.add(e)
    for s, e in right.turns:
        if ov_start <= s <= ov_end:
            candidates.add(s)
        if ov_start <= e <= ov_end:
            candidates.add(e)

    best_t = ov_start
    best_score = -1.0
    for t in sorted(candidates):
        score = _speech_in_window(left.turns, ov_start, t) + _speech_in_window(
            right.turns, t, ov_end
        )
        if score > best_score:
            best_score = score
            best_t = t
    return best_t


def _resolve_main_overlaps(
    main_blocks: list[_CandidateBlock], config: SegmentationConfig
) -> tuple[list[_CandidateBlock], list[_CandidateBlock]]:
    """Resolve overlapping main presenter blocks cleanly at optimal handoff boundaries.

    Returns `(resolved_main_blocks, demoted_short_blocks)`.
    """
    blocks = sorted(main_blocks, key=lambda b: (b.start, b.end, b.speaker))
    demoted: list[_CandidateBlock] = []

    max_iterations = max(10, len(blocks) * len(blocks) + 5)
    for _ in range(max_iterations):
        blocks.sort(key=lambda b: (b.start, b.end, b.speaker))
        changed = False

        for i in range(len(blocks) - 1):
            left = blocks[i]
            right = blocks[i + 1]
            if left.end <= right.start:
                continue

            # Case 1: `right` is fully nested inside `left`.
            if right.end <= left.end:
                left_in = _speech_in_window(left.turns, right.start, right.end)
                right_in = _speech_in_window(right.turns, right.start, right.end)
                if left_in >= right_in:
                    # `left` dominates this time window; absorb `right` as co-speaker/interjection.
                    left.absorbed_speakers.add(right.speaker)
                    demoted.append(right)
                    blocks.pop(i + 1)
                else:
                    # `right` dominates `[right.start, right.end]`; split `left` around `right`.
                    before_turns = _clip_turns_before(left.turns, right.start)
                    after_turns = _clip_turns_after(left.turns, right.end)
                    blocks.pop(i)
                    for part in (before_turns, after_turns):
                        if not part:
                            continue
                        sub = _CandidateBlock(speaker=left.speaker, turns=part)
                        is_main, _ = _classify_block(sub, config)
                        if is_main:
                            blocks.append(sub)
                        else:
                            demoted.append(sub)
                changed = True
                break

            # Case 2: Partial handoff overlap (`left.start <= right.start < left.end < right.end`).
            split_t = _find_optimal_split(left, right, right.start, left.end)
            new_left_turns = _clip_turns_before(left.turns, split_t)
            new_right_turns = _clip_turns_after(right.turns, split_t)

            # Fallback guard against degenerate zero-progress splits
            if (
                new_left_turns == left.turns
                and new_right_turns == right.turns
            ):
                mid = (right.start + left.end) / 2.0
                new_left_turns = _clip_turns_before(left.turns, mid)
                new_right_turns = _clip_turns_after(right.turns, mid)

            updated_pair: list[_CandidateBlock] = []
            for orig, new_turns in ((left, new_left_turns), (right, new_right_turns)):
                if not new_turns:
                    demoted.append(orig)
                    continue
                candidate = _CandidateBlock(
                    speaker=orig.speaker,
                    turns=new_turns,
                    absorbed_speakers=set(orig.absorbed_speakers),
                )
                is_main, _ = _classify_block(candidate, config)
                if is_main:
                    updated_pair.append(candidate)
                else:
                    demoted.append(candidate)

            blocks[i : i + 2] = updated_pair
            changed = True
            break

        if not changed:
            break

    blocks.sort(key=lambda b: (b.start, b.end, b.speaker))
    return blocks, demoted


def _apply_short_segment_policy(
    main_blocks: list[_CandidateBlock],
    short_blocks: list[tuple[_CandidateBlock, str]],
    config: SegmentationConfig,
) -> list[ExcludedSegment]:
    """Handle short blocks outside/inside main presenter blocks per `short_policy`."""
    if not short_blocks:
        return []

    main_blocks.sort(key=lambda b: (b.start, b.end))
    external_shorts: list[tuple[_CandidateBlock, str]] = []

    # First, mark short blocks completely contained within a main block as absorbed.
    for block, reason in sorted(short_blocks, key=lambda item: (item[0].start, item[0].end)):
        contained = False
        for main in main_blocks:
            if main.start <= block.start and block.end <= main.end:
                if block.speaker != main.speaker:
                    main.absorbed_speakers.add(block.speaker)
                contained = True
                break
        if not contained:
            external_shorts.append((block, reason))

    if config.short_policy == "exclude" or not main_blocks:
        return [
            ExcludedSegment(
                speaker=block.speaker,
                start=block.start,
                end=block.end,
                speech_duration=block.speech_duration,
                reason=reason,
            )
            for block, reason in external_shorts
        ]

    excluded: list[ExcludedSegment] = []

    if config.short_policy == "absorb-prev":
        for block, reason in external_shorts:
            absorbed = False
            for idx, main in enumerate(main_blocks):
                next_start = (
                    main_blocks[idx + 1].start
                    if idx + 1 < len(main_blocks)
                    else float("inf")
                )
                if block.start >= main.start and block.end <= next_start:
                    gap = max(0.0, block.start - main.end)
                    if gap <= config.absorb_max_gap:
                        main.end_override = max(main.end, block.end)
                        if block.speaker != main.speaker:
                            main.absorbed_speakers.add(block.speaker)
                        absorbed = True
                        break
            if not absorbed:
                excluded.append(
                    ExcludedSegment(
                        speaker=block.speaker,
                        start=block.start,
                        end=block.end,
                        speech_duration=block.speech_duration,
                        reason=reason,
                    )
                )

    elif config.short_policy == "absorb-next":
        for block, reason in reversed(external_shorts):
            absorbed = False
            for idx in range(len(main_blocks) - 1, -1, -1):
                main = main_blocks[idx]
                prev_end = main_blocks[idx - 1].end if idx > 0 else 0.0
                if block.end <= main.end and block.start >= prev_end:
                    gap = max(0.0, main.start - block.end)
                    if gap <= config.absorb_max_gap:
                        main.start_override = min(main.start, block.start)
                        if block.speaker != main.speaker:
                            main.absorbed_speakers.add(block.speaker)
                        absorbed = True
                        break
            if not absorbed:
                excluded.append(
                    ExcludedSegment(
                        speaker=block.speaker,
                        start=block.start,
                        end=block.end,
                        speech_duration=block.speech_duration,
                        reason=reason,
                    )
                )
        excluded.sort(key=lambda item: (item.start, item.end))

    elif config.short_policy == "absorb-nearest":
        for block, reason in external_shorts:
            best_idx: int | None = None
            best_gap = float("inf")
            best_side = ""

            for idx, main in enumerate(main_blocks):
                prev_end = main_blocks[idx - 1].end if idx > 0 else 0.0
                next_start = (
                    main_blocks[idx + 1].start
                    if idx + 1 < len(main_blocks)
                    else float("inf")
                )
                # Candidate: attach after `main`
                if block.start >= main.start and block.end <= next_start:
                    gap = max(0.0, block.start - main.end)
                    if gap <= config.absorb_max_gap and gap < best_gap:
                        best_gap = gap
                        best_idx = idx
                        best_side = "after"
                # Candidate: attach before `main`
                if block.end <= main.end and block.start >= prev_end:
                    gap = max(0.0, main.start - block.end)
                    if gap <= config.absorb_max_gap and gap < best_gap:
                        best_gap = gap
                        best_idx = idx
                        best_side = "before"

            if best_idx is not None:
                target = main_blocks[best_idx]
                if best_side == "after":
                    target.end_override = max(target.end, block.end)
                else:
                    target.start_override = min(target.start, block.start)
                if block.speaker != target.speaker:
                    target.absorbed_speakers.add(block.speaker)
            else:
                excluded.append(
                    ExcludedSegment(
                        speaker=block.speaker,
                        start=block.start,
                        end=block.end,
                        speech_duration=block.speech_duration,
                        reason=reason,
                    )
                )

    return excluded


def consolidate_segments(
    turns: list[RawTurn],
    config: SegmentationConfig,
    *,
    source_video: str = "",
    video_duration_sec: float | None = None,
) -> SegmentPlan:
    """Consolidate raw speaker turns into clean presenter segments."""
    config.validate()

    speaker_stats = _compute_speaker_stats(turns)
    if not turns:
        return SegmentPlan(
            source_video=source_video,
            video_duration_sec=video_duration_sec,
            segments=[],
            excluded_segments=[],
            speaker_stats=speaker_stats,
            segmentation_params=config.to_dict(),
        )

    candidate_blocks = _build_candidate_blocks(turns, config)

    main_blocks: list[_CandidateBlock] = []
    short_blocks: list[tuple[_CandidateBlock, str]] = []
    for block in candidate_blocks:
        is_main, reason = _classify_block(block, config)
        if is_main:
            main_blocks.append(block)
        else:
            short_blocks.append((block, reason))

    resolved_mains, demoted = _resolve_main_overlaps(main_blocks, config)
    for block in demoted:
        _, reason = _classify_block(block, config)
        short_blocks.append(
            (block, reason or "demoted during overlap resolution")
        )

    excluded_segments = _apply_short_segment_policy(
        resolved_mains, short_blocks, config
    )

    # Apply cut margins
    raw_bounds = [(b.start, b.end) for b in resolved_mains]
    adjusted_bounds: list[list[float]] = []
    for orig_start, orig_end in raw_bounds:
        new_start = max(0.0, orig_start - config.margin_before)
        new_end = orig_end + config.margin_after
        if video_duration_sec is not None:
            new_end = min(video_duration_sec, new_end)
        adjusted_bounds.append([new_start, new_end])

    if config.clamp_margin_overlap and len(adjusted_bounds) >= 2:
        for i in range(len(adjusted_bounds) - 1):
            if adjusted_bounds[i][1] > adjusted_bounds[i + 1][0]:
                orig_prev_end = raw_bounds[i][1]
                orig_next_start = raw_bounds[i + 1][0]
                midpoint = (orig_prev_end + orig_next_start) / 2.0
                adjusted_bounds[i][1] = min(adjusted_bounds[i][1], midpoint)
                adjusted_bounds[i + 1][0] = max(adjusted_bounds[i + 1][0], midpoint)

    segments: list[Segment] = []
    for idx, (block, (start, end)) in enumerate(
        zip(resolved_mains, adjusted_bounds), start=1
    ):
        if end <= start:
            continue
        absorbed_list = sorted(block.absorbed_speakers)
        note = (
            f"absorbed: {', '.join(absorbed_list)}" if absorbed_list else ""
        )
        segments.append(
            Segment(
                index=idx,
                speaker=block.speaker,
                start=round(start, 3),
                end=round(end, 3),
                speech_duration=round(block.speech_duration, 3),
                title="",
                enabled=True,
                output_filename=None,
                absorbed_speakers=absorbed_list,
                note=note,
            )
        )

    return SegmentPlan(
        source_video=source_video,
        video_duration_sec=video_duration_sec,
        segments=segments,
        excluded_segments=excluded_segments,
        speaker_stats=speaker_stats,
        segmentation_params=config.to_dict(),
    )
