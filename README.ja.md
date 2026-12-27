# KeystrokeX

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2011%20ARM64-lightgrey.svg)](#動作環境)
[![Built on kbd-audio](https://img.shields.io/badge/built%20on-kbd--audio-orange.svg)](https://github.com/ggerganov/kbd-audio)

[English](README.md) | **日本語**

KeystrokeX は、**自分の打鍵音を学習して、押されたキー（`a`–`z`、`0`–`9`、`space`、`Enter`、`Backspace`）を推測する GUI ツール**です。
録音形式（`.kbd`）とツールに [ggerganov/kbd-audio](https://github.com/ggerganov/kbd-audio) を利用しています。

> **倫理・法的注意** — 自分が所有する機器でのみ使用してください。他人の端末での録音・解析は法律違反になり得ます。
> 録音には機密情報が含まれ得るため、`data/` と `models/` は Git 管理外で公開されません。

---

## 特徴

- **GUI で完結** — 収集 → 学習 → 推論を 1 つの tkinter ウィンドウで。
- **収集モード** — 単語 / 文章 / 数字 / 全キー（a-z・0-9 を 1 キーずつ 5 回連続）/ 特定キー / ランダム文字。
  セッションにはモードが記録され、学習時に使うモードを選べます。
- **ノイズ除去** — 100Hz ハイパス + スペクトルゲートを学習・推論の両方に適用（学習タブで ON/OFF、設定はモデルに保存）。
- **リアルタイム推論** — 音量ゲート付きのオンセット検出 → キー分類。無入力時の環境音で `?` は出ません。
- **ファイル推論** — `.wav` / `.mp3` / `.flac` / `.ogg` / `.opus` / `.aiff` / `.m4a` / `.aac` / `.wma` / `.kbd` に対応
  （長いファイルは 30 秒ずつ分割処理）。
- **kbd-audio 互換** — 各セッションに `audio.kbd`（16kHz mono float32 raw = `record-full` と同形式）を保存。
- **ベースライン比較** — kbd-audio の keytap と同じ「平均波形テンプレート相関」を同梱。
- **整理機能** — セッション/モデルの個別削除、録音全削除、全モデル削除。

---

## 学習済みモデルのハードウェア

| | |
|---|---|
| **PC** | Microsoft Surface Laptop for Business 13in 1st Ed（Snapdragon X Plus 8-core） |
| **OS** | Windows 11 ARM64 |
| **キーボード** | 内蔵キーボード（日本語配列） |
| **マイク** | 内蔵マイク配列（Qualcomm Aqstic） |
| **録音形式** | 44.1kHz モノラル float32 |

---

## 仕組み

```
収集        表示された文字をタイプ → マイク音声 + グローバルキーフックの時刻
前処理      ノイズ除去 → スペクトルフラックスでオンセット検出 → キーイベントとアライメント
特徴量      対数メル 40 × 32 フレーム（オンセット周辺約 90ms）、ウィンドウごとに正規化
モデル      KeyNet: 小型 CNN（3 畳み込みブロック）→ 40 クラス（a-z, 0-9, space, enter, backspace, other）
学習        セッション単位の train/val 分割、拡張（時間ずれ・ノイズ・マスク）、label smoothing
推論        リアルタイム（オンセット検出 + 分類）またはファイル一括
```

---

## 結果（学習済みモデル）

上のハードウェアで収録した **15 セッション**（train 1,334 / val 419 打鍵、約 14 分）で学習：

| 指標 | 値 |
|---|---|
| 検証精度（別セッション） | **83.3 %** |
| kbd-audio keytap 方式（平均波形テンプレート） | 3.3 % |

![混同行列](docs/confusion_matrix_KeystrokeX_内蔵キーボード.png)

詳細: [レポート](docs/report_KeystrokeX_内蔵キーボード.json) · [学習曲線](docs/training_curve_KeystrokeX_内蔵キーボード.png)

---

## 学習済みモデル

**Releases** からダウンロード：

- [`KeystrokeX_Surface-Laptop-for-Business-13in-built-in-keyboard-Japanese-layout.pt`](https://github.com/kou03-source/KeystrokeX/releases/tag/model-builtin-keyboard-v1)

`models/` に入れて推論タブで選ぶだけ。このモデルは学習したキーボード・マイク位置専用です。

---

## 動作環境

- Windows 11 ARM64、Python 3.11+（3.13 arm64 で検証）
- `numpy` / `scipy` / `sounddevice` / `soundfile` / `pynput` / `matplotlib` / `scikit-learn` / `torch`
- 任意：MSYS2（CLANGARM64）— kbd-audio のビルド用

## インストール

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e .
```

`KeystrokeX.bat`（またはデスクトップのショートカット）で起動。コマンドからなら：

```powershell
.\.venv\Scripts\python -m keystrokex
```

### kbd-audio のビルド（任意）

```bash
git submodule update --init --recursive
# winget install MSYS2.MSYS2
# C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-clang-aarch64-toolchain mingw-w64-clang-aarch64-SDL2 mingw-w64-clang-aarch64-cmake mingw-w64-clang-aarch64-fftw make"
C:\msys64\usr\bin\bash.exe -lc "bash scripts/build_kbd_audio.sh"
```

ビルド後は `third_party/kbd-audio/build/` に `record-full.exe` / `keytap.exe` / `keytap3.exe` などが入ります。

---

## 使い方

### 1. 収集

マイクとキーボード名を選び、**収集モード**を選んで「収集開始」→ 表示された文字列をそのまま入力して Enter。

| モード | 内容 |
|---|---|
| 単語 | 打ちやすい英単語 |
| 文章 | 短い英文 |
| 数字 | 数字グループ |
| 全キー | a-z / 0-9 を 1 キーずつ 5 回連続 |
| 特定キー | 選んだキーを繰り返し（`backspace` は打ってから消す） |
| ランダム文字 | a-z のランダム列 |

セッションは `data/sessions/<日時>/` に `audio.wav`・`audio.kbd`・`events.json` として保存されます。
キーあたり 50〜100 サンプルを目安に複数セッション録り、1〜2 セッションを検証用に残してください。

### 2. 学習

使うモードにチェック → ノイズ除去の ON/OFF → epochs を設定して「学習開始」。
モデルは `models/`、評価レポートと混同行列は `docs/` に保存されます。

### 3. 推論

モデルとマイクを選んで「推論開始」、または「ファイルから推測...」で音声ファイルを指定。
`?` は「打鍵は検出したが確信度がしきい値未満」の意味で、既定ではテキストに出しません（推論タブのチェック）。

---

## なぜ `?` が出るのか

`?` は、検出したオンセットの確信度がしきい値未満だった印です。環境音・マウスクリック・声・机の振動も
音の変化なので、オンセット検出には**音量ゲート**（局所ノイズフロア + 9dB かつ −55dBFS 以上）を入れ、
`?` は既定で出力テキストに出さないようにしています。

---

## 構成

```
src/keystrokex/
  audio.py      マイク録音・デバイス列挙・.kbd/.wav I/O・ノイズ除去
  keylog.py     グローバルキーフック（正解ラベル）
  collect.py    セッション保存/読込、文字列生成
  features.py   対数メル、オンセット検出、アライメント
  dataset.py    セッション → 学習サンプル
  model.py      KeyNet (CNN)
  train.py      学習・評価・図の保存
  baseline.py   kbd-audio keytap 方式のテンプレート照合
  predict.py    ファイル一括 / リアルタイム推論
  kbd_audio.py  kbd-audio バイナリのラッパー
  app.py        tkinter GUI
scripts/        kbd-audio ビルド、Release 公開
third_party/    kbd-audio（サブモジュール）
tests/          ユニットテスト・合成データのスモークテスト
docs/           計画、監査レポート、評価結果
```

## テスト

```bash
.venv/Scripts/python -m pytest tests/test_units.py -q
.venv/Scripts/python tests/smoke_test.py
```

## プライバシー

- 実行時の外部通信はありません。
- `data/`（録音）と `models/` は Git 管理外で、何もアップロードされません。
- セッションメタデータにホスト名は記録しません。

## ライセンス

MIT — [LICENSE](LICENSE) を参照。`third_party/kbd-audio` も MIT です。
