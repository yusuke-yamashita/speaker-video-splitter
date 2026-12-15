"""Command-line interface for speaker-video-splitter (`analyze`, `refine`, `cut`)."""

from __future__ import annotations

import argparse
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from . import __version__
from .audio import extract_audio_wav, probe_video_duration
from .config import (
    VALID_DEVICES,
    VALID_SHORT_POLICIES,
    VALID_VIDEO_CODECS,
    AppConfig,
    load_config,
    resolve_hf_token,
)
from .cutter import cut_segments
from .diarizer import run_diarization
from .io_utils import (
    load_raw_diarization,
    load_segment_plan,
    save_raw_diarization,
    save_segment_plan,
)
from .models import RawDiarizationData, SegmentPlan, format_timestamp
from .segmenter import consolidate_segments


def _add_segmentation_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("区間整理（ブツ切り防止）オプション")
    group.add_argument(
        "--min-turn-duration",
        type=float,
        default=None,
        help="結合前に除外する極短ノイズ発話のしきい値（秒、デフォルト: 0.3）",
    )
    group.add_argument(
        "--max-gap",
        type=float,
        default=None,
        help="同一話者の発話を結合する最大空白時間（秒、デフォルト: 30.0）",
    )
    group.add_argument(
        "--min-duration",
        type=float,
        default=None,
        help="独立した発表区間とみなす最小時間（秒、デフォルト: 120.0）",
    )
    group.add_argument(
        "--min-speech-ratio",
        type=float,
        default=None,
        help="結合区間に対する実発話時間の最小割合 0.0-1.0（デフォルト: 0.3）",
    )
    group.add_argument(
        "--short-policy",
        choices=VALID_SHORT_POLICIES,
        default=None,
        help="min-duration 未満の短区間（司会・質問者等）の扱い（デフォルト: exclude）",
    )
    group.add_argument(
        "--absorb-max-gap",
        type=float,
        default=None,
        help="short-policy が absorb-* の場合に吸収対象とする最大間隔（秒、デフォルト: 30.0）",
    )
    group.add_argument(
        "--margin-before",
        type=float,
        default=None,
        help="切り出し開始を何秒早めるか（デフォルト: 2.0）",
    )
    group.add_argument(
        "--margin-after",
        type=float,
        default=None,
        help="切り出し終了を何秒遅らせるか（デフォルト: 2.0）",
    )
    group.add_argument(
        "--clamp-margin-overlap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="マージン追加で隣接区間が重なる場合に中間点でクランプする",
    )


def _apply_segmentation_overrides(
    config: AppConfig, args: argparse.Namespace
) -> None:
    seg = config.segmentation
    if args.min_turn_duration is not None:
        seg.min_turn_duration = args.min_turn_duration
    if args.max_gap is not None:
        seg.max_gap = args.max_gap
    if args.min_duration is not None:
        seg.min_duration = args.min_duration
    if args.min_speech_ratio is not None:
        seg.min_speech_ratio = args.min_speech_ratio
    if args.short_policy is not None:
        seg.short_policy = args.short_policy
    if args.absorb_max_gap is not None:
        seg.absorb_max_gap = args.absorb_max_gap
    if args.margin_before is not None:
        seg.margin_before = args.margin_before
    if args.margin_after is not None:
        seg.margin_after = args.margin_after
    if args.clamp_margin_overlap is not None:
        seg.clamp_margin_overlap = args.clamp_margin_overlap
    seg.validate()


def _print_plan_summary(plan: SegmentPlan, output_path: Path) -> None:
    print()
    print(f"=== 抽出された発表区間 ({len(plan.segments)} 件) ===")
    if not plan.segments:
        print(
            "  発表区間が検出されませんでした。`--min-duration` や `--max-gap` を緩めて再試行してください。"
        )
    else:
        for seg in plan.segments:
            extra = f"  ({seg.note})" if seg.note else ""
            print(
                f"  {seg.index:02d}. {seg.speaker:<14} "
                f"{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}  "
                f"長さ: {seg.duration:6.1f}s (実発話: {seg.speech_duration:6.1f}s){extra}"
            )

    if plan.excluded_segments:
        print(
            f"\n除外された短い区間（司会・質問者等）: {len(plan.excluded_segments)} 件 "
            f"(詳細は {output_path} の excluded_segments を参照)"
        )

    print(f"\n書き出し完了: {output_path}")
    print("次のステップ:")
    print(f"  1. {output_path} を開き、話者名 (`speaker`) や開始/終了時刻を必要に応じて編集")
    print(f"  2. `speaker-splitter cut {output_path}` で動画を書き出し")


def _default_raw_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.raw.json")


def _cmd_analyze(args: argparse.Namespace) -> int:
    config = load_config(args.config)

    # Apply diarization CLI overrides
    diar = config.diarization
    if args.model is not None:
        diar.model = args.model
    if args.device is not None:
        diar.device = args.device
    if args.num_speakers is not None:
        diar.num_speakers = args.num_speakers
    if args.min_speakers is not None:
        diar.min_speakers = args.min_speakers
    if args.max_speakers is not None:
        diar.max_speakers = args.max_speakers
    if args.exclusive is not None:
        diar.exclusive = args.exclusive
    diar.validate()

    _apply_segmentation_overrides(config, args)

    video_path = args.video.expanduser().resolve()
    output_path = args.output
    hf_token = resolve_hf_token(args.hf_token)

    print(f"[INFO] 動画を解析中: {video_path}", file=sys.stderr)
    video_duration = probe_video_duration(video_path)
    if video_duration is not None:
        print(
            f"[INFO] 動画長: {format_timestamp(video_duration)} ({video_duration:.1f}s)",
            file=sys.stderr,
        )

    if args.keep_audio is not None:
        wav_path = args.keep_audio
        print(f"[INFO] 音声を抽出中 -> {wav_path}", file=sys.stderr)
        extract_audio_wav(video_path, wav_path)
        turns, actual_device = run_diarization(
            wav_path,
            diar,
            hf_token=hf_token,
            show_progress=not args.no_progress,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="speaker_splitter_") as tmp_dir:
            wav_path = Path(tmp_dir) / "audio_16k_mono.wav"
            print("[INFO] 動画から音声 (16kHz mono WAV) を抽出中...", file=sys.stderr)
            extract_audio_wav(video_path, wav_path)
            turns, actual_device = run_diarization(
                wav_path,
                diar,
                hf_token=hf_token,
                show_progress=not args.no_progress,
            )

    print(f"[INFO] 生の発話ターン数: {len(turns)} 件", file=sys.stderr)

    if not args.no_save_raw:
        raw_path = args.raw_output or _default_raw_output_path(output_path)
        raw_data = RawDiarizationData(
            source_video=str(video_path),
            video_duration_sec=video_duration,
            model=diar.model,
            device=actual_device,
            turns=turns,
        )
        save_raw_diarization(raw_data, raw_path)
        print(
            f"[INFO] 生の話者分離結果を保存しました: {raw_path} "
            "(`refine` でしきい値のみ再調整可能)",
            file=sys.stderr,
        )

    plan = consolidate_segments(
        turns,
        config.segmentation,
        source_video=str(video_path),
        video_duration_sec=video_duration,
    )
    save_segment_plan(plan, output_path)
    if args.also_csv is not None:
        save_segment_plan(plan, args.also_csv)
        print(f"[INFO] CSV も書き出しました: {args.also_csv}", file=sys.stderr)

    _print_plan_summary(plan, output_path)
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _apply_segmentation_overrides(config, args)

    raw_data = load_raw_diarization(args.raw_json)
    plan = consolidate_segments(
        raw_data.turns,
        config.segmentation,
        source_video=raw_data.source_video,
        video_duration_sec=raw_data.video_duration_sec,
    )
    save_segment_plan(plan, args.output)
    if args.also_csv is not None:
        save_segment_plan(plan, args.also_csv)
        print(f"[INFO] CSV も書き出しました: {args.also_csv}", file=sys.stderr)

    _print_plan_summary(plan, args.output)
    return 0


def _cmd_cut(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cut_cfg = config.cutting

    if args.reencode is not None:
        cut_cfg.reencode = args.reencode
    if args.video_codec is not None:
        cut_cfg.video_codec = args.video_codec
    if args.crf is not None:
        cut_cfg.crf = args.crf
    if args.preset is not None:
        cut_cfg.preset = args.preset
    if args.videotoolbox_quality is not None:
        cut_cfg.videotoolbox_quality = args.videotoolbox_quality
    if args.audio_codec is not None:
        cut_cfg.audio_codec = args.audio_codec
    if args.audio_bitrate is not None:
        cut_cfg.audio_bitrate = args.audio_bitrate
    if args.ext is not None:
        cut_cfg.output_extension = args.ext
    cut_cfg.validate()

    plan = load_segment_plan(args.segments_file, video_override=args.video)
    results = cut_segments(
        plan,
        output_dir=args.output_dir,
        config=cut_cfg,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print("\n=== 実行予定の ffmpeg コマンド ===")
        for res in results:
            print(f"# {res.output_path}")
            print(shlex.join(res.command))
        return 0

    written = sum(1 for r in results if r.status == "written")
    skipped = sum(1 for r in results if r.status == "skipped_exists")
    failed = sum(1 for r in results if r.status == "failed")
    print(
        f"\n完了: 書き出し={written} 件, スキップ={skipped} 件, 失敗={failed} 件 "
        f"(出力先: {args.output_dir})"
    )
    return 1 if failed > 0 else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speaker-splitter",
        description=(
            "複数の発表者が順番に登壇する長尺動画から、話者分離 (pyannote.audio) と "
            "ffmpeg を用いて発表者ごとの動画を自動分割する2ステップCLIツール。"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{analyze,refine,cut}",
    )

    # --- Step 1: analyze ---
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Step 1: 動画から音声抽出・話者分離を行い、segments.json を生成する",
    )
    p_analyze.add_argument("video", type=Path, help="入力動画ファイル (MP4, MOV, MKV 等)")
    p_analyze.add_argument(
        "-c", "--config", type=Path, default=None, help="TOML設定ファイル (例: config.toml)"
    )
    p_analyze.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("segments.json"),
        help="出力ファイルパス (.json または .csv、デフォルト: segments.json)",
    )
    p_analyze.add_argument(
        "--also-csv",
        type=Path,
        default=None,
        help="JSONに加えて CSV も同時出力する場合の出力パス",
    )
    p_analyze.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="生の話者分離ターン JSON の保存先（デフォルト: <output>.raw.json）",
    )
    p_analyze.add_argument(
        "--no-save-raw",
        action="store_true",
        help="生の話者分離ターン JSON を保存しない",
    )
    p_analyze.add_argument(
        "--keep-audio",
        type=Path,
        default=None,
        help="抽出した 16kHz モノラル WAV を削除せず指定パスに保存する",
    )
    p_analyze.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face アクセストークン（未指定時は HF_TOKEN 環境変数 / .env を参照）",
    )
    p_analyze.add_argument(
        "--no-progress",
        action="store_true",
        help="pyannote.audio の進捗バー表示を無効化する",
    )

    diar_group = p_analyze.add_argument_group("話者分離 (pyannote.audio) オプション")
    diar_group.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face モデルID（デフォルト: pyannote/speaker-diarization-community-1）",
    )
    diar_group.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default=None,
        help="推論デバイス (auto / mps / cuda / cpu、デフォルト: auto)",
    )
    diar_group.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="話者数が事前に分かっている場合に指定",
    )
    diar_group.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="話者数の下限",
    )
    diar_group.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="話者数の上限",
    )
    diar_group.add_argument(
        "--exclusive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="pyannote 4.x の排他的話者分離出力を使用する",
    )

    _add_segmentation_args(p_analyze)
    p_analyze.set_defaults(func=_cmd_analyze)

    # --- Step 1.5: refine ---
    p_refine = subparsers.add_parser(
        "refine",
        help="保存済みの生データ (segments.raw.json) からしきい値のみ再調整して segments.json を再生成する",
    )
    p_refine.add_argument(
        "raw_json",
        type=Path,
        help="`analyze` で保存された生データ JSON (例: segments.raw.json)",
    )
    p_refine.add_argument(
        "-c", "--config", type=Path, default=None, help="TOML設定ファイル"
    )
    p_refine.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("segments.json"),
        help="出力ファイルパス (.json または .csv、デフォルト: segments.json)",
    )
    p_refine.add_argument(
        "--also-csv",
        type=Path,
        default=None,
        help="JSONに加えて CSV も同時出力する場合の出力パス",
    )
    _add_segmentation_args(p_refine)
    p_refine.set_defaults(func=_cmd_refine)

    # --- Step 2: cut ---
    p_cut = subparsers.add_parser(
        "cut",
        help="Step 2: segments.json (または .csv) を読み込み、ffmpeg で動画を一括切り出しする",
    )
    p_cut.add_argument(
        "segments_file",
        type=Path,
        help="Step 1 で作成・編集した segments.json または segments.csv",
    )
    p_cut.add_argument(
        "-c", "--config", type=Path, default=None, help="TOML設定ファイル"
    )
    p_cut.add_argument(
        "-d",
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="切り出し動画の出力先ディレクトリ（デフォルト: output）",
    )
    p_cut.add_argument(
        "--video",
        type=Path,
        default=None,
        help="元動画ファイルパスを上書き指定（CSV読み込み時や動画移動時に使用）",
    )
    p_cut.add_argument(
        "--reencode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="再エンコードしてフレーム精度で書き出す（デフォルト: --no-reencode = -c copy）",
    )
    p_cut.add_argument(
        "--video-codec",
        choices=VALID_VIDEO_CODECS,
        default=None,
        help="--reencode 時の映像コーデック (libx264 / h264_videotoolbox)",
    )
    p_cut.add_argument(
        "--crf",
        type=int,
        default=None,
        help="libx264 使用時の CRF 品質値 0-51（デフォルト: 18）",
    )
    p_cut.add_argument(
        "--preset",
        type=str,
        default=None,
        help="libx264 使用時のエンコードプリセット（デフォルト: medium）",
    )
    p_cut.add_argument(
        "--videotoolbox-quality",
        type=int,
        default=None,
        help="h264_videotoolbox 使用時の品質 1-100（デフォルト: 65）",
    )
    p_cut.add_argument(
        "--audio-codec",
        type=str,
        default=None,
        help="--reencode 時の音声コーデック（デフォルト: aac）",
    )
    p_cut.add_argument(
        "--audio-bitrate",
        type=str,
        default=None,
        help="--reencode 時の音声ビットレート（デフォルト: 192k）",
    )
    p_cut.add_argument(
        "--ext",
        type=str,
        default=None,
        help="出力ファイル拡張子の上書き（例: .mp4）",
    )
    p_cut.add_argument(
        "--overwrite",
        action="store_true",
        help="出力先に同名ファイルが存在する場合に上書きする",
    )
    p_cut.add_argument(
        "--dry-run",
        action="store_true",
        help="実際には書き出さず、予定ファイルと ffmpeg コマンドのみ表示する",
    )
    p_cut.set_defaults(func=_cmd_cut)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[INFO] 中断されました。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
