# KeystrokeX

マイクで拾った**打鍵音**から、押されたキー（`a`–`z`、`0`–`9`、スペース、Enter、Backspace）を学習して推測する GUI ツールです。
[ggerganov/kbd-audio](https://github.com/ggerganov/kbd-audio) の録音形式（`.kbd`）とツールを利用しています。

> **注意（倫理・法）**: 自分が所有する PC・キーボードでの実験用です。他人の端末での録音・解析は法律違反になり得ます。
> また、収集した録音には入力内容（パスワード等）が含まれ得るため、`data/` と `models/` は Git 管理外にしています。

## 仕組み

1. **収集**: 画面に表示されたランダムな英小文字列をタイプしてもらい、マイク音声（44.1kHz mono）とキー押下時刻（グローバルキーフック）を同時に記録。
2. **前処理**: ノイズ除去（100Hz ハイパス＋スペクトルゲート）→ スペクトルフラックスでオンセットを検出し、キーイベント時刻とアライメント。各打鍵の周辺（約90ms）を対数メルスペクトログラム（40メル × 32フレーム）に変換。
3. **学習**: 小型 CNN（KeyNet）で 40 クラス（a–z, 0–9, space, enter, backspace, other）を分類。セッション単位で train/val を分割。
4. **推論**: マイクを常時監視し、オンセットごとにキーを推定してテキスト化。

## セットアップ（Windows ARM64 / Python 3.13 で検証）

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e .
```

### kbd-audio のビルド（任意）

`third_party/kbd-audio` はサブモジュールです。

```bash
git submodule update --init --recursive
# MSYS2 (clangarm64) を入れてから:
#   winget install MSYS2.MSYS2
#   C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-clang-aarch64-toolchain mingw-w64-clang-aarch64-SDL2 mingw-w64-clang-aarch64-cmake mingw-w64-clang-aarch64-fftw make"
C:\msys64\usr\bin\bash.exe -lc "bash scripts/build_kbd_audio.sh"
```

ビルド後は `third_party/kbd-audio/build/` に `record-full.exe`, `keytap.exe`, `keytap3.exe` などが入ります。
KeystrokeX のセッションは `audio.kbd`（16kHz mono float32 raw = kbd-audio の record-full と同形式）を保存するので、
`keytap3.exe audio.kbd ..\data` や `view-gui.exe audio.kbd` でそのまま開けます。

## 使い方

`KeystrokeX.bat` をダブルクリック（または `.venv\Scripts\python -m keystrokex`）。

1. **収集タブ**: マイク・キーボード名・**収集モード**を選んで「収集開始」→ 表示された文字列をそのまま入力して Enter。
   - **単語**: 打ちやすい英単語を並べた行（日常の文章に近いデータ）
   - **文章**: 短い英文
   - **数字**: 数字とスペースの行（例: `482 9137 06 7351`）
   - **特定キー**: 選んだキー（a–z / 0–9 / space / enter / backspace）を繰り返す行。特定キーのデータを重点的に集めたいときに。
     backspace は「表示された行を打つ → Backspace で全部消す → Enter」の練習になる。
   - **ランダム文字**: a–z のランダム列（キーごとの件数を均等に集めたいときに）
   - 1行 = 約35文字。10行で 350 打鍵ほど。**キーごとに数十〜100サンプル**を目安に、複数セッション録音する。
   - セッションにはモードが記録され、**学習タブでモードごとに使う/使わないを選択できる**。
2. **学習タブ**: 使うモードにチェック → 「学習開始」。val 精度と混同行列が `docs/` に保存される。
3. **推論タブ**: モデルとマイクを選んで「推論開始」→ 打鍵すると推定テキストが表示される。
   - 「モデル削除」「全モデル削除」でモデルを削除できる。
4. **削除**: 学習タブのセッション一覧で「選択を削除」「録音を全削除」「録音とモデルを全削除」。
5. **ノイズ除去**: 学習タブのチェックで ON/OFF（既定 ON）。設定はモデルに記録され、推論時はその設定に従う。
   「ファイルから推測...」で録音ファイルの一括推測も可能。
   **対応形式: `.wav` / `.mp3` / `.flac` / `.ogg` / `.opus` / `.aiff` / `.m4a` / `.aac` / `.wma` / `.kbd`**
   （wav/mp3/flac/ogg 等は soundfile で読み込み、読めない形式は ffmpeg があれば使用。長いファイルも 30 秒ずつ分割処理）

## 構成

```
src/keystrokex/
  audio.py     マイク録音・デバイス列挙・.kbd/.wav I/O
  keylog.py    グローバルキーフックでラベル取得
  collect.py   セッション保存・読み込み・文字列生成
  features.py  対数メル・オンセット検出・アライメント
  dataset.py   セッション→学習サンプル
  model.py     KeyNet (CNN)
  train.py     学習・評価・図の保存
  baseline.py  kbd-audio keytap 方式（平均波形相関）のベースライン
  predict.py   ファイル一括 / リアルタイム推論
  kbd_audio.py kbd-audio ツールの呼び出し
  app.py       tkinter GUI
tests/smoke_test.py  合成打鍵音による一連の流れの検証
```

## 推論で「?」が出るのはなぜ？

`?` は「打鍵らしい音は検出したが、どのキーか確信度がしきい値未満だった」印です。
無入力時の雑音やマウスクリック・声・机の振動も「音の変化」なので、以前はそれらでも `?` が出ていました。
現在は次の対策が入っています：

- **音量ゲート**: 局所ノイズフロア + 9dB 以上、かつ -55dBFS 以上の音量がある変化だけを打鍵候補にする（無音・環境音では反応しない）
- **? は既定でテキストに出さない**（推論タブの「? はテキストに出さない」チェック。外すと `?` を表示）
- 確信度のしきい値は推論タブのスライダーで調整可能（高いほど厳しくなる）

## 学習済みモデル

GitHub Releases に、学習に使ったキーボード名付きで置いています（`models/` は Git 管理外）。

- **[Releases: model-builtin-keyboard-v1](https://github.com/kou03-source/KeystrokeX/releases/tag/model-builtin-keyboard-v1)**
  — 内蔵キーボード (Kota-PC) モデル `KeystrokeX_builtin-keyboard_Kota-PC.pt`（40 クラス、val_acc 59.7%）

自分のモデルを Releases に上げるには:

```bash
export GITHUB_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill | grep '^password=' | cut -d= -f2-)
.venv/Scripts/python scripts/publish_release.py --tag model-builtin-keyboard-v1
```

## ライセンス

MIT License（`third_party/kbd-audio` も MIT License、`third_party/kbd-audio/LICENSE` を参照）。
