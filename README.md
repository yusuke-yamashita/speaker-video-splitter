# speaker-video-splitter

複数の発表者が順番に登壇する長尺の動画ファイル（MP4 / MOV / MKV 等）から、`pyannote.audio` による話者分離と `ffmpeg` を組み合わせて、**発表者ごとの動画ファイルを自動分割・書き出し**する Python CLI ツールです。

Apple Silicon Mac（MPS / CPU フォールバック）での実用を想定し、いきなり動画を切らずに **「Step 1: 解析して区間ファイル出力 → 内容を確認・微調整 → Step 2: 一括書き出し」** の 2 ステップで安全に作業できます。

---

## 主な特徴

- **2ステップワークフロー**:
  1. `analyze`: 音声抽出・話者分離・区間整理を行い、編集しやすい `segments.json`（または `.csv`）を出力
  2. `cut`: 確認・編集済みの `segments.json` を読み込み、`ffmpeg` で `01_speakerA.mp4`, `02_speakerB.mp4` を一括書き出し
- **ブツ切り防止ロジック**:
  - 同一話者の発話が一定時間（デフォルト `30秒`）以内の空白・相槌・短い質問を挟んで続く場合は 1 つの発表として自動結合
  - 一定時間（デフォルト `2分 = 120秒`）未満の短い話者・区間は司会・質問者等とみなし、独立した動画にしない（除外 / 隣接区間への吸収を切替可能）
  - 交代時にわずかに話者が重なった場合も、発話量から最適な境界を自動算出して重複を解消
  - 切り出し時の前後マージン（デフォルト開始 `-2秒` / 終了 `+2秒`）を自動付与
- **しきい値だけの高速再調整 (`refine`)**:
  - `analyze` 実行時に生の話者分離結果（`segments.raw.json`）も保存するため、`--min-duration` や `--max-gap` を変えたいときに重い AI 推論をやり直さず一瞬で `segments.json` を再生成可能
- **高速・無劣化書き出し & フレーム精度再エンコード両対応**:
  - デフォルトは `-c copy` で無劣化・高速書き出し
  - キーフレームのズレが気になる場合は `--reencode`（`libx264` または Apple Silicon 向けの高速ハードウェアエンコード `h264_videotoolbox`）を指定可能
- **macOS (Apple Silicon) 向け安定化対策**:
  - `PYTORCH_ENABLE_MPS_FALLBACK=1` を自動設定し、MPS 未対応オペレーションや推論時エラー発生時は自動で CPU へフォールバック
  - 抽出した 16kHz モノラル WAV をメモリ上の波形辞書として `pyannote.audio` に渡すことで、macOS で起きやすい `torchcodec` / FFmpeg 共有ライブラリ不整合エラーを回避
  - `pyannote.audio` 4.x / 3.x の両 API に対応

---

## ディレクトリ構成

```text
speaker-video-splitter/
├── README.md                       # セットアップ手順・使い方
├── AGENTS.md                       # AI エージェント向けの対話型動画分割・命名ワークフロー
├── pyproject.toml                  # プロジェクト定義・依存関係（uv / pip 対応）
├── requirements.txt                # venv + pip 向け依存パッケージ一覧
├── .python-version                 # 推奨 Python バージョン (3.12)
├── .env.example                    # HF_TOKEN 設定テンプレート
├── .gitignore
├── config.example.toml             # しきい値・書き出し設定のサンプル
├── src/
│   └── speaker_video_splitter/
│       ├── __init__.py
│       ├── __main__.py             # `python -m speaker_video_splitter` 用
│       ├── cli.py                  # CLI エントリポイント (analyze / refine / cut)
│       ├── config.py               # TOML 設定・環境変数 / .env 読み込み
│       ├── models.py               # データモデル・時刻フォーマット変換
│       ├── audio.py                # ffmpeg 音声抽出・ffprobe 動画情報取得
│       ├── diarizer.py             # pyannote.audio 話者分離 (MPS / CPU フォールバック)
│       ├── segmenter.py            # ブツ切り防止・司会除外・重複解消・マージン適用
│       ├── io_utils.py             # segments.json / segments.csv / raw.json 入出力
│       └── cutter.py               # ffmpeg 一括動画切り出し (-c copy / --reencode)
└── tests/
    ├── test_segmenter.py           # 区間整理ロジックの単体テスト
    ├── test_io_and_config.py       # JSON/CSV 入出力・時刻パース・TOML 設定テスト
    └── test_cutter_integration.py  # 実 ffmpeg を使った切り出し結合テスト
```

---

## 初回セットアップ手順（macOS）

### 1. `ffmpeg` のインストール

Homebrew を使って `ffmpeg`（`ffprobe` 同梱）をインストールします。

```bash
brew install ffmpeg
ffmpeg -version
```

### 2. Python 環境の構築（`uv` または `venv`）

Python 3.10 以上が必要です（Apple Silicon での `torch` / `pyannote.audio` 4.x の安定性から **Python 3.11〜3.12** を推奨します）。

#### 方法 A: `uv` を使う場合（推奨）

```bash
cd speaker-video-splitter
uv sync
```

以降、`uv run speaker-splitter ...` で実行できます（または `source .venv/bin/activate` で有効化）。

#### 方法 B: `venv` + `pip` を使う場合

```bash
cd speaker-video-splitter
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

> 開発・テスト用ツール（`pytest`）も入れる場合:
> - `uv`: `uv sync --extra dev`
> - `pip`: `pip install -e ".[dev]"`

### 3. Hugging Face の利用規約同意とアクセストークン設定

`pyannote.audio` の話者分離モデルは Hugging Face のゲート付きリポジトリ（Gated Model）です。初回のみ以下を行ってください。

1. [Hugging Face](https://huggingface.co/) にログイン（未登録の場合は無料アカウントを作成）。
2. 使用するモデルページを開き、利用規約（User conditions）に同意する:
   - デフォルトモデル（`pyannote.audio` 4.x 推奨）:
     - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   - `--model pyannote/speaker-diarization-3.1` を使う場合は以下 **両方** に同意が必要:
     - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
     - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. [Hugging Face Access Tokens](https://huggingface.co/settings/tokens) で **Read 権限** のトークンを発行する。
4. トークンを `.env` ファイルまたは環境変数に設定する:

```bash
cp .env.example .env
# .env を開き、HF_TOKEN=hf_your_access_token_here を発行したトークンに書き換える
```

またはシェル環境変数として直接指定することもできます:

```bash
export HF_TOKEN="hf_your_access_token_here"
```

---

## 使い方

### Step 1: 動画の解析と区間ファイル（`segments.json`）の作成

```bash
# 基本実行（デフォルト設定で segments.json と segments.raw.json を生成）
uv run speaker-splitter analyze event_recording.mp4

# よく使うオプション指定の例
uv run speaker-splitter analyze event_recording.mp4 \
  -o segments.json \
  --max-gap 30 \
  --min-duration 120 \
  --margin-before 2 \
  --margin-after 2 \
  --num-speakers 5
```

- 話者数が事前に分かっている場合は `--num-speakers`（または `--min-speakers` / `--max-speakers`）を指定すると分離精度が安定します。
- Excel や Numbers で編集したい場合は `-o segments.csv` または `--also-csv segments.csv` も利用できます。

### （任意）しきい値だけの高速再調整 (`refine`)

「2分未満のLT発表が除外されてしまった」「空白結合を45秒にしたい」「発表直後の質疑応答も発表者動画に含めたい」といった場合、保存済みの `segments.raw.json` を使って **AI 推論を再実行せずに一瞬で** `segments.json` を作り直せます。

```bash
uv run speaker-splitter refine segments.raw.json \
  --min-duration 90 \
  --max-gap 45 \
  --short-policy absorb-prev \
  -o segments.json
```

### `segments.json` の確認・編集

生成された `segments.json` の例:

```json
{
  "schema_version": 1,
  "source_video": "/path/to/event_recording.mp4",
  "video_duration": "01:02:15.400",
  "video_duration_sec": 3735.4,
  "segments": [
    {
      "index": 1,
      "enabled": true,
      "speaker": "SPEAKER_01",
      "title": "",
      "start": "00:01:28.000",
      "end": "00:18:02.000",
      "duration_sec": 994.0,
      "speech_duration_sec": 860.5,
      "output_filename": null,
      "absorbed_speakers": ["SPEAKER_02"],
      "note": "absorbed: SPEAKER_02"
    }
  ]
}
```

書き出し前に以下のような編集が簡単に行えます:

- **`speaker` を実名に変更**: `"SPEAKER_01"` → `"speakerA"` や `"山田太郎"` に書き換えると、出力ファイル名が自動で `01_speakerA.mp4` / `01_山田太郎.mp4` になります。
- **`title` を追記**: `"title": "基調講演"` のように設定すると `01_山田太郎_基調講演.mp4` になります。
- **`start` / `end` を微調整**: `"HH:MM:SS.mmm"` 形式だけでなく `"12:30"` や秒数 `750.5` でも認識します（`duration_sec` は手動修正不要で自動再計算されます）。
- **`enabled` を `false` に変更**: 特定の区間だけ書き出しをスキップできます。
- **`output_filename` を明示指定**: 任意のファイル名で書き出したい場合のみ指定します（例: `"Event vol.1 #1 「発表タイトル」.mp4"` のようにスペースや日本語記号もそのまま保持されます）。

### Step 2: 発表者ごとの動画を一括切り出し

```bash
# まずは --dry-run で出力ファイル名と ffmpeg コマンドを確認
uv run speaker-splitter cut segments.json --dry-run

# デフォルト（-c copy: 無劣化・高速）で output/ に書き出し
uv run speaker-splitter cut segments.json -d output

# キーフレームのズレが気になる場合（フレーム精度で再エンコード）
uv run speaker-splitter cut segments.json -d output --reencode

# macOS Apple Silicon のハードウェアエンコーダで高速に再エンコードする場合
uv run speaker-splitter cut segments.json -d output --reencode --video-codec h264_videotoolbox

# CSV ファイルから切り出す場合（元動画パスを --video で指定）
uv run speaker-splitter cut segments.csv --video event_recording.mp4 -d output
```

### 設定ファイル（`config.toml`）での運用

毎回長いオプションを打つ代わりに、`config.example.toml` をコピーして利用できます。

```bash
cp config.example.toml config.toml
# config.toml を好みに合わせて編集

uv run speaker-splitter analyze event_recording.mp4 -c config.toml
uv run speaker-splitter cut segments.json -c config.toml -d output
```

同じ項目を CLI 引数でも指定した場合は、**CLI 引数が優先**されます。

---

## ブツ切り防止パラメータの目安

| パラメータ | デフォルト | 説明・調整のコツ |
| :--- | :--- | :--- |
| `--max-gap` | `30.0` 秒 | 同一話者の空白結合しきい値。デモやスライド切替で長い無音がある場合は `45`〜`60` に上げる |
| `--min-duration` | `120.0` 秒 | 発表者区間とみなす最小時間。LT（ライトニングトーク）がある場合は `60`〜`90` に下げる |
| `--min-speech-ratio` | `0.3` | 区間内の実発話割合の下限。他者発表中の相槌のみの誤検出を防止（無音デモが多い場合は `0.2` に） |
| `--short-policy` | `exclude` | 短い区間（司会・質問者等）の扱い。質疑応答を発表末尾に含めたい場合は `absorb-prev`、司会の紹介を冒頭に含めたい場合は `absorb-next` |
| `--margin-before` / `--margin-after` | `2.0` 秒 | 開始・終了の余白。`-c copy` で頭切れしやすい場合は `3.0`〜`5.0` に広げるか `--reencode` を使用 |

---

## テストの実行

```bash
# pytest がある場合
uv run pytest

# 標準ライブラリ unittest での実行（ffmpeg が PATH にあれば結合テストも実行）
uv run python -m unittest discover -s tests -v
```

---

## トラブルシューティング

- **`401` / `403` / Gated Repo エラーが出る**:
  - Hugging Face のモデルページで利用規約への同意が完了しているか確認してください。
  - `.env` または環境変数 `HF_TOKEN` が正しく設定されているか確認してください。
- **MPS 実行時にエラーが出る・不安定な場合**:
  - 通常は自動で CPU にフォールバックしますが、`--device cpu` を明示指定することもできます。
- **`-c copy` で冒頭数秒が止まる・カット位置が数秒ズレる**:
  - 動画のキーフレーム間隔に依存する仕様です。`--reencode`（または `--reencode --video-codec h264_videotoolbox`）を付けて書き出してください。
