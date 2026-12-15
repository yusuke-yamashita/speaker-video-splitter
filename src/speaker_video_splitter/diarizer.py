"""Speaker diarization wrapper around `pyannote.audio`.

Designed for macOS (Apple Silicon MPS with automatic CPU fallback) and
compatible with both `pyannote.audio` 3.x and 4.x:
- Enables `PYTORCH_ENABLE_MPS_FALLBACK=1` prior to importing PyTorch.
- Loads extracted 16 kHz PCM WAV into memory via Python's stdlib `wave` module
  and passes `{"waveform": tensor, "sample_rate": sr}` to avoid `torchcodec` /
  FFmpeg shared-library issues on macOS.
- Automatically adapts to `token=` (4.x) vs `use_auth_token=` (3.x) and
  `DiarizeOutput.speaker_diarization` (4.x) vs `Annotation` (3.x).
"""

from __future__ import annotations

import inspect
import os
import sys
import wave
from pathlib import Path
from typing import Any

from .config import DiarizationConfig
from .models import RawTurn


def _resolve_device(requested: str, torch_mod: Any) -> Any:
    """Resolve requested device (`auto` | `mps` | `cuda` | `cpu`) with fallback."""
    mps_ok = (
        hasattr(torch_mod.backends, "mps")
        and torch_mod.backends.mps.is_available()
        and torch_mod.backends.mps.is_built()
    )
    cuda_ok = bool(torch_mod.cuda.is_available())

    if requested == "auto":
        if mps_ok:
            return torch_mod.device("mps")
        if cuda_ok:
            return torch_mod.device("cuda")
        return torch_mod.device("cpu")

    if requested == "mps":
        if mps_ok:
            return torch_mod.device("mps")
        print(
            "[WARN] MPS が利用できない環境のため、CPU にフォールバックします。",
            file=sys.stderr,
        )
        return torch_mod.device("cpu")

    if requested == "cuda":
        if cuda_ok:
            return torch_mod.device("cuda")
        print(
            "[WARN] CUDA が利用できない環境のため、CPU にフォールバックします。",
            file=sys.stderr,
        )
        return torch_mod.device("cpu")

    return torch_mod.device("cpu")


def _load_wav_as_waveform_dict(
    wav_path: Path, np_mod: Any, torch_mod: Any
) -> dict[str, Any]:
    """Load a 16-bit PCM WAV file into `{"waveform": Tensor(C, T), "sample_rate": int}`."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(
            f"16-bit PCM WAV を想定していますが sample_width={sample_width} です: {wav_path}"
        )

    samples = np_mod.frombuffer(raw_bytes, dtype=np_mod.int16).astype(np_mod.float32)
    samples /= 32768.0

    if n_channels == 1:
        waveform_np = samples[np_mod.newaxis, :]
    else:
        waveform_np = samples.reshape(-1, n_channels).T

    # Copy to ensure the numpy array is writable before converting to a PyTorch tensor.
    waveform = torch_mod.from_numpy(waveform_np.copy())
    return {"waveform": waveform, "sample_rate": sample_rate}


def _load_pyannote_pipeline(pipeline_cls: Any, model_id: str, hf_token: str | None) -> Any:
    """Load pretrained pyannote pipeline across both 3.x and 4.x signatures."""
    sig = inspect.signature(pipeline_cls.from_pretrained)
    kwargs: dict[str, Any] = {}
    if hf_token:
        if "token" in sig.parameters:
            kwargs["token"] = hf_token
        elif "use_auth_token" in sig.parameters:
            kwargs["use_auth_token"] = hf_token
        else:
            kwargs["token"] = hf_token

    try:
        pipeline = pipeline_cls.from_pretrained(model_id, **kwargs)
    except Exception as exc:
        msg = str(exc)
        if any(
            hint in msg.lower()
            for hint in ("401", "403", "gated", "unauthorized", "token", "access")
        ):
            raise RuntimeError(
                f"Hugging Face モデル `{model_id}` の取得に失敗しました。\n"
                "以下を確認してください:\n"
                f"  1. https://huggingface.co/{model_id} で利用規約 (User conditions) に同意済みか\n"
                "     (3.1 利用時は https://huggingface.co/pyannote/segmentation-3.0 への同意も必要)\n"
                "  2. 環境変数 `HF_TOKEN`（または `.env` / `--hf-token`）に Read 権限のトークンを設定済みか\n"
                f"元のエラー: {exc}"
            ) from exc
        raise

    if pipeline is None:
        raise RuntimeError(
            f"モデル `{model_id}` をロードできませんでした。"
            "Hugging Face の利用規約への同意と `HF_TOKEN` の設定を確認してください。"
        )
    return pipeline


def _extract_turns(output: Any, *, exclusive: bool = False) -> list[RawTurn]:
    """Extract sorted `RawTurn` list from pyannote 3.x (`Annotation`) or 4.x (`DiarizeOutput`)."""
    annotation = output
    if exclusive and hasattr(output, "exclusive_speaker_diarization"):
        annotation = output.exclusive_speaker_diarization
    elif hasattr(output, "speaker_diarization"):
        annotation = output.speaker_diarization

    turns: list[RawTurn] = []
    if hasattr(annotation, "itertracks"):
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            if turn.end > turn.start:
                turns.append(
                    RawTurn(
                        speaker=str(speaker),
                        start=float(turn.start),
                        end=float(turn.end),
                    )
                )
    else:
        for item in annotation:
            if len(item) == 2:
                turn, speaker = item
            elif len(item) == 3:
                turn, _, speaker = item
            else:
                raise RuntimeError(f"予期しない pyannote 出力形式です: {item!r}")
            if turn.end > turn.start:
                turns.append(
                    RawTurn(
                        speaker=str(speaker),
                        start=float(turn.start),
                        end=float(turn.end),
                    )
                )

    turns.sort(key=lambda t: (t.start, t.end, t.speaker))
    return turns


def run_diarization(
    wav_path: Path,
    config: DiarizationConfig,
    *,
    hf_token: str | None = None,
    show_progress: bool = True,
) -> tuple[list[RawTurn], str]:
    """Run speaker diarization on a 16 kHz PCM WAV file.

    Returns `(raw_turns, actual_device_str)`.
    """
    config.validate()

    # Enable partial CPU fallback for unsupported Apple Silicon MPS ops before importing torch.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    try:
        import numpy as np
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "話者分離に必要なライブラリ (`torch`, `numpy`, `pyannote.audio`) がインストールされていません。\n"
            "`uv sync` または `pip install -r requirements.txt` を実行してください。"
        ) from exc

    device = _resolve_device(config.device, torch)
    print(f"[INFO] モデルをロード中: {config.model} (device={device})", file=sys.stderr)
    pipeline = _load_pyannote_pipeline(Pipeline, config.model, hf_token)

    actual_device = device
    try:
        pipeline.to(actual_device)
    except (RuntimeError, NotImplementedError) as exc:
        if actual_device.type == "mps":
            print(
                f"[WARN] MPS へのモデル転送に失敗したため CPU へフォールバックします: {exc}",
                file=sys.stderr,
            )
            actual_device = torch.device("cpu")
            pipeline.to(actual_device)
        else:
            raise

    audio_input = _load_wav_as_waveform_dict(wav_path, np, torch)

    call_kwargs: dict[str, Any] = {}
    if config.num_speakers is not None:
        call_kwargs["num_speakers"] = config.num_speakers
    if config.min_speakers is not None:
        call_kwargs["min_speakers"] = config.min_speakers
    if config.max_speakers is not None:
        call_kwargs["max_speakers"] = config.max_speakers

    def _invoke() -> Any:
        if show_progress:
            try:
                from pyannote.audio.pipelines.utils.hook import ProgressHook

                with ProgressHook() as hook:
                    return pipeline(audio_input, hook=hook, **call_kwargs)
            except Exception:
                return pipeline(audio_input, **call_kwargs)
        return pipeline(audio_input, **call_kwargs)

    print(
        f"[INFO] 話者分離を実行中 (device={actual_device})...",
        file=sys.stderr,
    )
    try:
        output = _invoke()
    except (RuntimeError, NotImplementedError) as exc:
        if actual_device.type == "mps":
            print(
                f"[WARN] MPS 推論中にエラーが発生したため CPU で再実行します: {exc}",
                file=sys.stderr,
            )
            actual_device = torch.device("cpu")
            pipeline.to(actual_device)
            output = _invoke()
        else:
            raise

    turns = _extract_turns(output, exclusive=config.exclusive)
    return turns, str(actual_device)
