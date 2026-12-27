# KeystrokeX 開発プラン

## 目的
このPCの打鍵音から学習し、キー入力（a-z, 0-9, space, Enter, Backspace）を推測する GUI プログラムを作り、GitHub に公開する。
kbd-audio (https://github.com/ggerganov/kbd-audio) の録音形式・ツール・アルゴリズムを活用する。

## 環境（実測）
- Windows 11 ARM64 (Qualcomm)、Python 3.13 arm64
- マイク: 内蔵マイク配列 (Qualcomm Aqstic) — sounddevice から 44.1k/48k で録音可能
- torch: PyTorch CPU index の win_arm64 wheel (2.16.0+cpu) を使用
- kbd-audio: MSYS2 CLANGARM64 でネイティブビルド（record-full / keytap / keytap3 など）
  - WSL でもビルド可能だが、このPCの WSL は SDL 音声初期化でハングしたため不採用

## 設計
1. **収集**: ランダム英小文字列を GUI 表示 → ユーザーがタイプ → マイク音声（44.1kHz）+ グローバルキーフックのイベント時刻を保存
   - 保存形式: `data/sessions/<日時>/audio.wav`、`audio.kbd`（16kHz raw = kbd-audio 互換）、`events.json`
   - 時刻は録音開始基準の相対秒。クロックずれは後段のオンセットアライメントで吸収
2. **特徴量**: スペクトルフラックスでオンセット検出 → イベント時刻と全体オフセットを探索してアライメント → オンセット基準 ±（16ms前〜75ms後）を対数メル 40×32 に変換、ウィンドウごとに正規化
3. **モデル**: KeyNet（3ブロックの CNN、約 30 万パラメータ、29クラス）
4. **学習**: セッション単位で train/val 分割、Augmentation（時間シフト・ノイズ・マスク）、Cosine LR、label smoothing
5. **推論**: リアルタイム（リングバッファ + オンセット検出 + 分類）とファイル一括
6. **ベースライン**: kbd-audio keytap と同じ「16kHz・0.3s 平均波形テンプレートとの最大相互相関」で比較

## マイルストーン
- [x] M0 環境構築・kbd-audio ビルド・マイク録音確認
- [x] M1 収集ツール・GUI・合成データでのスモークテスト
- [ ] M2 実データ収集（内蔵マイク・内蔵キーボード）
- [ ] M3 学習・評価（ベースラインとの比較）
- [ ] M4 リアルタイム推論の精度確認
- [x] M5 README 整備・GitHub 公開・モデルを Releases へ
- [x] M6 数字キー追加・総合監査と修正（docs/audit_report.md）

## リスク
- 内蔵マイクの位置・感度により打鍵音が小さい → 収録後に SNR を確認、必要なら感度設定や外部マイク
- キーごとのデータ不足 → キーあたり 50〜100 サンプルを目安に複数セッション
- 同じ日に録ったデータだけで評価すると過楽観 → 別セッション（できれば別日）を val に
