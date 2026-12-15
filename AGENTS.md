# AGENTS.md — 対話型での動画分割・命名ワークフロー

このリポジトリは、長尺のイベント録画ファイルから発表者ごとの動画を自動分割する CLI ツール `speaker-video-splitter` です。
ユーザーが動画の分割・話者名の指定・タイトル付けを依頼したときは、**いきなり `cut` を実行せず**、以下の対話フローに沿って進めてください。

---

## 実行環境の前提

- Apple Silicon Mac の場合は `arm64` シェル上で `uv` を使って実行する（`PATH` に `~/.local/bin` が無い場合は `~/.local/bin/uv` を使用）。
- 動画・音声の解析はローカル AI（`pyannote.audio`）で行われるため、外部へメディアデータを送信しない。

---

## 対話ワークフロー

### Step 1: 解析（`analyze`）または既存 `segments.json` の確認

- まだ `segments.json` が無い場合、または新しい動画が指定された場合は Step 1 を実行する:
  ```bash
  uv run speaker-splitter analyze "<動画ファイル>" -o segments.json
  ```
- すでに `segments.json`（および `segments.raw.json`）が存在する場合は、中身を読み込んで現在の区間一覧を確認する。

### Step 2: 区間の確認と改善提案

抽出した区間を **Markdown の表** でユーザーに見やすく提示する（番号、検出話者ID、開始、終了、長さ）。
その際、以下を必ずチェックして提案する：

1. **同一話者が短い空白で分断されていないか**
   - 例: `01` と `02` が同じ `SPEAKER_XX` で間隔が 30〜60 秒程度の場合、「同じ発表の途中（デモ・質問等）であれば `refine --max-gap 45` などで結合できます」と提案する。
2. **司会・オープニング・クロージング・不要区間が混ざっていないか**
   - 不要な区間は `enabled: false` で除外できることを案内する。
3. **質疑応答を含めたいか**
   - 必要なら `uv run speaker-splitter refine segments.raw.json --short-policy absorb-prev -o segments.json` を提案する。

### Step 3: イベント名・話者名・タイトルの対話ヒアリング

ユーザーから以下の情報を確認する（タイムテーブルや Connpass のテキスト等がすでに与えられている場合は、時間順・発表時間と照合した**割り当て案を先に作成して確認**を求める）：

1. **イベント名**（例: `JaSST nano vol 55`）
2. **各区間の話者名（`speaker`）と発表タイトル（`title`）**
3. **採番の開始番号**（通常は有効な区間に対して `#1`, `#2`, ...。不要区間はスキップして連番を振る）

#### 出力ファイル名の標準フォーマット

特に別指定がなければ、各有効区間の `output_filename` は以下の形式で設定する：

```text
{イベント名} #{番号} 「{タイトル}」.mp4
```

**例:**
```text
JaSST nano vol 55 #1 「探索的テストの ”頭の中” を書き出してみたの」.mp4
```

- タイトル内にファイル名として使えない半角記号（`/`, `\`, `:`, `*`, `?`, `"`, `<`, `>`, `|`）が含まれる場合は、自然な全角記号（`”`, `：`, `？`, `／` 等）に置き換える。
- `segments.json` には以下の 3 項目をすべて記録する：
  - `"speaker"`: 発表者名（管理・一覧確認用）
  - `"title"`: 発表タイトル
  - `"output_filename"`: 上記フォーマットのファイル名（拡張子 `.mp4` 付き）

### Step 4: `segments.json` の更新と `--dry-run` 確認

1. 確定した内容で `segments.json` を更新する。
2. まず `--dry-run` を実行し、書き出されるファイル名・時間範囲・コマンド一覧をユーザーに提示する：
   ```bash
   uv run speaker-splitter cut segments.json -d output --dry-run
   ```
3. ユーザーから OK をもらってから本番の切り出しを実行する：
   ```bash
   # デフォルト（高速・無劣化）
   uv run speaker-splitter cut segments.json -d output

   # キーフレームのズレが気になる場合（フレーム精度で再エンコード）
   uv run speaker-splitter cut segments.json -d output --reencode --video-codec h264_videotoolbox
   ```

### Step 5: Slack 確認メッセージの出力

切り出しまたはリネームが完了したら、そのまま Slack にコピペできる確認用メッセージをチャットに出力する。

**フォーマット例:**
```text
動画編集完了しました。チェックお願いできますか。
1. JaSST nano vol.50 #1 「テスト設計を楽しもう」（やまずん）
2. JaSST nano vol.50 #2 「スクラムの中で生きる」（タスマニアデビ男）
3. JaSST nano vol.50 #3 「恋をするのはテストマネジメントみたいだね」（山田太郎）
```

