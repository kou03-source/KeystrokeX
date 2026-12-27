# KeystrokeX 品質監査レポート（2026-12-27）

対象: `src/keystrokex/*.py` 全体、`tests/`、録音セッションのデータ形式。
方法: コード読解 + ユニットテスト（`tests/test_units.py` 23件）+ 合成音でのスモークテスト（`tests/smoke_test.py`）。

## 1. 発見した不具合と修正

| # | 不具合 | 重大度 | 原因 | 該当箇所 | 修正 | テスト |
|---|--------|--------|------|----------|------|--------|
| 1 | 無入力時にも「?」が出る | 高 | オンセット検出に音量ゲートがなく、雑音・マウスクリック・声でも打鍵と誤認。低確信度を無条件に「?」としてテキストに追記 | `features.pick_onsets`, `predict.LivePredictor`, `app._predict_event_ui` | `frame_energy_db()` を追加し、局所ノイズフロア+9dB かつ -55dBFS 以上の音量がある変化だけを打鍵候補に。GUI に「? はテキストに出さない」チェック（既定 ON）を追加 | `test_pick_onsets_silence_no_false_positive`, `test_unknown_hidden_by_default_and_backspace_deletes` |
| 2 | 数字キー（0–9）が推測できない | 中 | `TARGET_KEYS` に数字がなく、`normalize_key` が数字を `other` 扱い。数字モード・特定キーにも数字なし | `keylog.py`, `collect.py`, `app.py` | 0–9 を対象キーに追加（40クラス）、収集モード「数字」追加、特定キーの選択肢に 0–9 を追加 | `test_target_keys_include_digits`, `test_normalize_digits_letters_specials`, `test_generate_lines_modes` |
| 3 | ファイル推測でテキストが二重表示される | 高 | `_file_done_ui` が `predict_file` の `text` を挿入した後、イベントごとに `_predict_event_ui` が同じ文字を再挿入 | `app._file_done_ui` | `text` の直接挿入をやめ、イベント列からのみ組み立て（backspace や ? 非表示の設定も正しく反映） | `test_file_done_does_not_duplicate_text` |
| 4 | キー長押し（オートリピート）で同じラベルのイベントが量産される | 中 | 離鍵前の再押下を区別していなかった | `keylog.KeyLogger`, `dataset.py`, `baseline.py` | 2回目以降の押下に `repeat: true` を付け、学習データ・ベースラインから除外 | `test_session_roundtrip_and_dataset_filters` |
| 5 | 録音中にコールバックが取りこぼすと以降のラベル時刻がずれる | 中 | サンプル位置↔時刻を開始時刻からの線形対応だけとしていた | `audio.Recorder`, `features.align_events`, `collect.py`, `dataset.py`, `baseline.py` | ブロック到着時刻から対応表 `clock_anchors` を作成しセッションに保存、`align_events` が補間して使用 | `test_align_events_with_anchors_compensates_dropped_audio`, `test_save_session_stores_anchors` |
| 6 | 長い音声ファイルで一括ノイズ除去によりメモリを大量消費 | 中 | `predict_audio` がファイル全体を一括で `denoise()` | `audio.py`, `predict.Predictor` | `denoise_chunked()`（30秒ブロック + 前後0.5秒余白）に変更 | `test_denoise_chunked_matches_full_and_keeps_length` |
| 7 | UI 更新中の例外1件で画面が固まる | 高 | `_poll` のハンドラで例外が出ると `after` の再登録が行われない | `app._poll` | キュー項目ごとに try/except。エラーはステータスバーに表示 | GUI テスト（App 構築・描画ロジック） |
| 8 | ファイル推測中に画面が固まる・二重実行できる | 中 | メインスレッドで推測を実行していた | `app.predict_from_file` | ワーカースレッド化し `file_done` / `file_error` で UI 更新、実行中フラグで二重実行を防止 | 上記 GUI テスト |
| 9 | Backspace 練習で OK/不一致の表示がすぐ消える | 低 | フィードバック設定後に `_show_collect_line` がヒントで上書き | `app._on_entry_return` | 行表示の後にフィードバックを設定する順序に修正 | コードレビュー |
| 10 | epochs / val 割合の入力異常で例外 | 低 | Spinbox の値を無検査で `int()` / `float()` | `app.start_train` | try/except と範囲クランプ（epochs 1–1000, val 0.05–0.5） | コードレビュー |
| 11 | 推論停止→再開で旧スレッドが動き続ける | 中 | 停止時にスレッドを待たず、`_running` フラグだけ共有 | `predict.LivePredictor` | 世代カウンタ `_thread_gen` + `stop()` で `join(1.0)` | コードレビュー |
| 12 | バッファ先頭付近のオンセットを毎回再評価 | 低 | 切り出し不可のピークを processed に記録していなかった | `predict.LivePredictor._loop` | 処理済みに更新 | コードレビュー |
| 13 | 音が極端に弱いイベントがラベルノイズになる | 中 | 音量に関係なく全イベントを学習に使用 | `dataset.extract_session_samples` | オンセット強度が中央値の 10% 未満のイベントを除外し、除外件数をログ出力 | `test_session_roundtrip_and_dataset_filters` |
| 14 | セッション1件だけの学習で val 精度が過楽観 | 低 | 同一セッション内でランダム分割していた（警告なし） | `train.train_model` | 警告ログと `val_is_same_session` フラグを記録 | `test_split_single_session_fallback` |

## 2. 検証した範囲

- ユニットテスト 23 件すべて成功（2026-12-27 実行）。
- スモークテスト: 合成打鍵 4 セッション（39クラス）で学習→推論→ベースライン比較が完走（val_acc 0.99、ベースライン 0.36）。
- 確認済みの正常動作: マイク列挙・録音、セッション保存/読込、キーログ（英数・space/enter/backspace・修飾キー・リピート）、ノイズ除去、オンセット検出の音量ゲート、wav/mp3/flac/ogg 読み込み、30秒チャンク推論、モデルの保存・削除・再読込、セッション削除、GUI の ? 非表示と backspace 反映。

## 3. 未検証・既知の制限

- 実マイクでの 1 時間超の連続推論（メモリは 2.5 秒リングバッファ固定なので増え続けない設計だが、実測は未実施）。
- 日本語 IME 変換中の入力は対象外（直接英数入力を想定）。未確定文字列の Backspace 等はキーとして記録されるが、文字列との対応は保証しない。
- 2 キーが 40ms 以内の同時押し（ロールオーバー）は 1 オンセットに統合される。
- 旧 29 クラスモデルは数字を推測できない。数字対応のため**再学習が必要**。
- kbd-audio の `keytap.exe` での実測比較は未実施（ベースラインは同じ方式の Python 再実装で代用）。
- 実データでの精度・混同行列は再学習後に確認。

## 4. 今後の改善提案

- 実データ量を増やし、キーごとの精度を混同行列で確認（弱いキーは「特定キー」モードで追加収集）。
- オンセット検出のしきい値をユーザーごとの環境音に合わせて自動キャリブレーション。
- 連続打鍵をまとめて扱う系列モデルや、n-gram によるテキスト補正。

## 5. 総合評価

データ取得→保存→学習→推論→表示の各工程で、時刻同期・重複・誤検出・UI 停止・メモリ使用に関する実用上の不具合を修正した。
ユニットテストと合成データのスモークテストは安定して通る。**実用レベル（B+）** だが、実データでの再学習と長時間運用の実測が残る。
