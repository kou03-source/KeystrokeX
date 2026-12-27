"""KeystrokeX のユニットテスト（マイク不要・合成データで検証）。

実行: .venv\\Scripts\\python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from keystrokex.audio import SAMPLE_RATE, denoise, denoise_chunked, load_audio, resample, save_wav  # noqa: E402
from keystrokex.collect import generate_lines, load_session, save_session  # noqa: E402
from keystrokex.dataset import build_dataset, extract_session_samples  # noqa: E402
from keystrokex.features import (  # noqa: E402
    N_FRAMES,
    N_MELS,
    SR,
    WIN_SAMPLES,
    align_events,
    extract_window,
    frame_energy_db,
    log_mel,
    onset_strength,
    pick_onsets,
)
from keystrokex.keylog import CLASSES, TARGET_KEYS, normalize_key  # noqa: E402
from keystrokex.predict import Predictor, display_char  # noqa: E402
from keystrokex.train import split_by_session  # noqa: E402


def _clicks(rng, n: int = 3, dur_s: float = 3.0, amp: float = 0.2, noise: float = 0.0005):
    a = (rng.standard_normal(int(SR * dur_s)) * noise).astype(np.float32)
    times = np.linspace(0.5, dur_s - 0.6, n)
    for t in times:
        j = int(t * SR)
        nlen = int(0.05 * SR)
        a[j : j + nlen] += (rng.standard_normal(nlen) * amp * np.exp(-np.arange(nlen) / (0.01 * SR))).astype(np.float32)
    return a, times


class TestKeylog(unittest.TestCase):
    def test_normalize_digits_letters_specials(self):
        class K:
            def __init__(self, char=None, name=None):
                self.char = char
                self.name = name

        self.assertEqual(normalize_key(K(char="a")), ("a", "a"))
        self.assertEqual(normalize_key(K(char="A")), ("a", "A"))
        self.assertEqual(normalize_key(K(char="7")), ("7", "7"))
        self.assertEqual(normalize_key(K(char=" ")), ("space", "space"))
        self.assertEqual(normalize_key(K(char="\r")), ("enter", "enter"))
        self.assertEqual(normalize_key(K(char="\x08")), ("backspace", "backspace"))
        self.assertEqual(normalize_key(K(name="backspace")), ("backspace", "backspace"))
        self.assertEqual(normalize_key(K(name="enter")), ("enter", "enter"))
        self.assertEqual(normalize_key(K(name="shift")), ("other", "shift"))
        self.assertEqual(normalize_key(K(char="!")), ("other", "'!'"))

    def test_target_keys_include_digits(self):
        for d in "0123456789":
            self.assertIn(d, TARGET_KEYS)
        self.assertIn("backspace", TARGET_KEYS)
        self.assertEqual(len(CLASSES), len(TARGET_KEYS) + 1)
        self.assertEqual(len(set(CLASSES)), len(CLASSES))


class TestCollect(unittest.TestCase):
    def test_generate_lines_modes(self):
        for mode in ("words", "sentences", "digits", "random"):
            lines = generate_lines(5, mode=mode, seed=1)
            self.assertEqual(len(lines), 5)
            for ln in lines:
                self.assertTrue(ln.strip())
                self.assertTrue(all(c.islower() or c == " " or c.isdigit() for c in ln))
        # 数字モードは数字とスペースのみ
        for ln in generate_lines(5, mode="digits", seed=1):
            self.assertTrue(all(c.isdigit() or c == " " for c in ln))
        # 特定キー（数字）
        lines = generate_lines(3, mode="key", key="7", seed=1)
        self.assertTrue(all("7" in ln for ln in lines))
        self.assertTrue(lines[0].count("7") >= 10)
        # 特定キー（backspace）は短めの行
        lines = generate_lines(5, mode="key", key="backspace", seed=1)
        self.assertTrue(all(len(ln) <= 20 for ln in lines))

    def test_generate_allkeys_covers_all_keys(self):
        lines = generate_lines(10, mode="allkeys", seed=1)
        text = " ".join(lines)
        for k in "abcdefghijklmnopqrstuvwxyz0123456789":
            self.assertGreaterEqual(text.count(k), 5, f"key {k}")
        # 各グループは同じ文字の繰り返し（1キーずつ連打する形式）
        for tok in text.split(" "):
            self.assertEqual(len(set(tok)), 1, f"token={tok!r}")

    def test_session_roundtrip_and_dataset_filters(self):
        rng = np.random.default_rng(0)
        audio, times = _clicks(rng, n=4, dur_s=3.0)
        events = []
        for t in times:
            events.append({"key": "a", "raw": "a", "press": float(t), "release": float(t) + 0.05})
            events.append({"key": "5", "raw": "5", "press": float(t) + 0.001, "release": None, "repeat": True})
            events.append({"key": "other", "raw": "shift", "press": float(t) + 0.002, "release": None})
        # 3つ目のクリックは弱くする（弱すぎるイベント除外の確認用）
        audio[int((times[2] + 0.01) * SR) : int((times[2] + 0.12) * SR)] *= 0.0001
        with tempfile.TemporaryDirectory() as td:
            d = save_session(Path(td) / "s1", audio, SAMPLE_RATE, 0.0, events, {"keyboard": "t", "mode": "words"})
            self.assertTrue((d / "audio.wav").exists() and (d / "audio.kbd").exists() and (d / "events.json").exists())
            sess = load_session(d)
            self.assertEqual(len(sess["events"]), len(events))
            self.assertTrue(sess["events"][1]["repeat"])
            self.assertAlmostEqual(sess["events"][0]["press"], float(times[0]), places=4)
            res = extract_session_samples(sess)
            self.assertIsNotNone(res)
            # repeat のイベントは除外される（4クリック×2件 → 最大8件、repeat分は入らない）
            self.assertLessEqual(len(res["y"]), 8)
            self.assertEqual(res["X"].shape[1:], (N_MELS, N_FRAMES))
            ds = build_dataset([d])
            self.assertEqual(len(ds["y"]), len(res["y"]))
            self.assertEqual(ds["dropped"], res["dropped"])


class TestFeatures(unittest.TestCase):
    def test_log_mel_shape_and_norm(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(WIN_SAMPLES).astype(np.float32)
        lm = log_mel(x)
        self.assertEqual(lm.shape, (N_MELS, N_FRAMES))
        self.assertAlmostEqual(float(lm.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(lm.std()), 1.0, places=3)
        # 短い入力でもエラーにならない
        self.assertEqual(log_mel(np.zeros(10, dtype=np.float32)).shape, (N_MELS, N_FRAMES))

    def test_extract_window_bounds(self):
        x = np.arange(1000, dtype=np.float32)
        self.assertEqual(len(extract_window(x, 0)), WIN_SAMPLES)
        self.assertEqual(len(extract_window(x, 5000)), WIN_SAMPLES)
        w = extract_window(x, 500)
        self.assertEqual(w[0], 0.0)  # 先頭はゼロ詰め
        self.assertEqual(w[706], 500.0)

    def test_pick_onsets_silence_no_false_positive(self):
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(SR * 5) * 0.0006).astype(np.float32)
        nov, hop = onset_strength(noise, SR)
        en = frame_energy_db(noise, SR)
        self.assertEqual(len(pick_onsets(nov, hop, SR, energy_db=en)), 0)
        # エネルギーゲートなしだと誤検出が起きること（テストの意義の確認）
        self.assertGreater(len(pick_onsets(nov, hop, SR)), 0)

    def test_pick_onsets_detects_clicks(self):
        rng = np.random.default_rng(1)
        a, times = _clicks(rng, n=3, dur_s=3.0, amp=0.05, noise=0.0006)
        for use_denoise in (False, True):
            x = denoise(a, SR) if use_denoise else a
            nov, hop = onset_strength(x, SR)
            en = frame_energy_db(x, SR)
            pk = pick_onsets(nov, hop, SR, energy_db=en)
            found = sorted(float(p * hop / SR) for p in pk)
            self.assertEqual(len(found), 3, f"denoise={use_denoise} found={found}")
            for t, f in zip(times, found):
                self.assertLess(abs(t - f), 0.03)

    def test_align_events_recovers_offset(self):
        rng = np.random.default_rng(2)
        a, times = _clicks(rng, n=4, dur_s=3.0, amp=0.1, noise=0.0005)
        nov, hop = onset_strength(a, SR)
        # イベント時刻を +60ms ずらして渡しても、アライメントで正しい位置に寄る
        events = [{"key": "a", "press": float(t) + 0.06} for t in times]
        aligned = align_events(nov, hop, events, audio_t0=0.0, sr=SR)
        for ev, t in zip(aligned, times):
            self.assertLess(abs(ev["onset_sample"] / SR - t), 0.03)

    def test_denoise_reduces_noise_keeps_length(self):
        rng = np.random.default_rng(3)
        a = (rng.standard_normal(SR * 2) * 0.02).astype(np.float32)
        t = np.arange(len(a)) / SR
        a += (0.05 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
        b = denoise(a, SR)
        self.assertEqual(len(a), len(b))
        self.assertLess(float(np.sqrt((b[: SR // 2] ** 2).mean())), float(np.sqrt((a[: SR // 2] ** 2).mean())) * 0.5)
        # 短すぎる入力はそのまま返す
        short = np.zeros(100, dtype=np.float32)
        self.assertEqual(len(denoise(short, SR)), 100)


class TestAudioIO(unittest.TestCase):
    def test_resample(self):
        a = np.zeros(4800, dtype=np.float32)
        self.assertEqual(len(resample(a, 48000, 44100)), 4410)
        self.assertEqual(len(resample(a, 44100, 44100)), 4800)

    def test_load_audio_formats(self):
        import soundfile as sf

        rng = np.random.default_rng(4)
        a = (rng.standard_normal(SR) * 0.05).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            save_wav(p / "a.wav", a, SR)
            sf.write(str(p / "a.mp3"), a, SR)
            sf.write(str(p / "a.flac"), a, SR)
            sf.write(str(p / "a.ogg"), a, SR)
            for name in ("a.wav", "a.mp3", "a.flac", "a.ogg"):
                x, sr = load_audio(p / name)
                self.assertEqual(sr, SR)
                self.assertGreater(len(x), SR * 0.9)
            with self.assertRaises(Exception):
                load_audio(p / "missing.wav")


class TestPredict(unittest.TestCase):
    def _make_model(self, tmp: Path):
        from keystrokex.keylog import CLASSES as CLS
        from keystrokex.model import KeyNet, save_model

        m = KeyNet(len(CLS))
        save_model(tmp / "m.pt", m, {"classes": list(CLS), "keyboard": "t", "denoise": True})
        return tmp / "m.pt"

    def test_display_char(self):
        self.assertEqual(display_char("space"), " ")
        self.assertEqual(display_char("enter"), "\n")
        self.assertEqual(display_char("backspace"), "⌫")
        self.assertEqual(display_char("other"), "·")
        self.assertEqual(display_char("5"), "5")

    def test_predict_audio_silence_returns_no_events(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as td:
            pred = Predictor(self._make_model(Path(td)), threshold=0.0)
            silence = (rng.standard_normal(SR * 4) * 0.0006).astype(np.float32)
            self.assertEqual(pred.predict_audio(silence, SR), [])

    def test_predict_audio_chunking_same_onsets(self):
        rng = np.random.default_rng(6)
        with tempfile.TemporaryDirectory() as td:
            pred = Predictor(self._make_model(Path(td)), threshold=0.0)
            a, times = _clicks(rng, n=4, dur_s=12.0, amp=0.1, noise=0.0005)
            full = pred.predict_audio(a, SR)
            chunked = pred.predict_audio(a, SR, chunk_s=3.0)
            self.assertEqual(len(full), 4)
            self.assertEqual(len(chunked), 4)
            for e1, e2 in zip(full, chunked):
                self.assertLess(abs(e1["time"] - e2["time"]), 0.01)

    def test_predict_file_wav_and_kbd(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pred = Predictor(self._make_model(tmp), threshold=0.0)
            a, _ = _clicks(rng, n=2, dur_s=2.0, amp=0.1, noise=0.0005)
            save_wav(tmp / "x.wav", a, SR)
            text, events = pred.predict_file(tmp / "x.wav")
            self.assertEqual(len(events), 2)
            self.assertEqual(len(text), len(events))


class TestTrain(unittest.TestCase):
    def test_split_by_session_no_leak(self):
        session = np.array(["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10, dtype=object)
        tr, va = split_by_session(session, val_fraction=0.34, seed=0)
        self.assertEqual(set(session[tr]) & set(session[va]), set())
        self.assertTrue(tr.any() and va.any())

    def test_split_single_session_fallback(self):
        session = np.array(["s1"] * 20, dtype=object)
        tr, va = split_by_session(session, val_fraction=0.2, seed=0)
        self.assertTrue(tr.any() and va.any())
        self.assertFalse((tr & va).any())


class TestAuditFixes(unittest.TestCase):
    def test_align_events_with_anchors_compensates_dropped_audio(self):
        """録音中に音声が 0.25 秒抜けても、anchors（サンプル↔時刻の対応表）で正しく合う。"""
        rng = np.random.default_rng(11)
        sr = SR
        drop = int(0.25 * sr)  # 1.5s 付近で抜けたサンプル数
        real_times = [0.5, 1.2, 1.8, 2.4]
        audio = (rng.standard_normal(int(3.0 * sr) - drop) * 0.0005).astype(np.float32)
        nlen = int(0.05 * sr)
        click = (rng.standard_normal(nlen) * 0.2 * np.exp(-np.arange(nlen) / (0.01 * sr))).astype(np.float32)
        sample_of = {}
        for t in real_times:
            s = int(t * sr) if t < 1.5 else int(t * sr) - drop
            sample_of[t] = s
            audio[s : s + nlen] += click
        anchors = [[0.0, 0], [1.5, int(1.5 * sr)], [1.5 + 0.25, int(1.5 * sr)], [3.0, len(audio)]]
        nov, hop = onset_strength(audio, sr)
        events = [{"key": "a", "press": t} for t in real_times]
        aligned = align_events(nov, hop, events, audio_t0=0.0, sr=sr, anchors=anchors)
        for ev, t in zip(aligned, real_times):
            self.assertLess(abs(ev["onset_sample"] - sample_of[t]) / sr, 0.03, f"t={t}")
        # anchors なしだと 1.5s 以降のずれ（0.25s）を吸収できないことも確認
        aligned_no = align_events(nov, hop, events, audio_t0=0.0, sr=sr)
        self.assertGreater(abs(aligned_no[-1]["onset_sample"] - sample_of[2.4]) / sr, 0.1)

    def test_denoise_chunked_matches_full_and_keeps_length(self):
        rng = np.random.default_rng(13)
        a = (rng.standard_normal(SR * 4) * 0.02).astype(np.float32)
        t = np.arange(len(a)) / SR
        a += (0.05 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
        full = denoise(a, SR)
        ch = denoise_chunked(a, SR, block_s=1.0, margin_s=0.3)
        self.assertEqual(len(ch), len(a))
        # 短い入力は denoise と同じ結果
        short = a[:SR].copy()
        self.assertTrue(np.array_equal(denoise_chunked(short, SR, block_s=10.0), denoise(short, SR)))
        # 分割してもノイズは十分抑えられている（端の小さい差は許容）
        self.assertLess(float(np.sqrt((ch[: SR // 2] ** 2).mean())), float(np.sqrt((a[: SR // 2] ** 2).mean())) * 0.5)
        self.assertLess(float(np.abs(ch - full).mean()), float(np.abs(full).mean()) * 0.5 + 1e-4)

    def test_save_session_stores_anchors(self):
        rng = np.random.default_rng(12)
        audio = (rng.standard_normal(SR) * 0.001).astype(np.float32)
        anchors = [[0.0, 0], [0.5, SR // 2], [1.0, SR]]
        with tempfile.TemporaryDirectory() as td:
            d = save_session(Path(td) / "s", audio, SAMPLE_RATE, 0.0, [{"key": "a", "press": 0.1, "release": 0.2}], {"keyboard": "t"}, anchors=anchors)
            sess = load_session(d)
            self.assertEqual(sess["anchors"], anchors)
            self.assertEqual(len(sess["anchors"][0]), 2)


class TestGuiLogic(unittest.TestCase):
    """GUI の表示ロジック（? の非表示・backspace の削除・二重表示の有無）を検証。"""

    @classmethod
    def setUpClass(cls):
        try:
            import tkinter as tk

            from keystrokex.app import App
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"tkinter 不可: {exc}")
        try:
            cls.root = tk.Tk()
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"ディスプレイ不可: {exc}")
        cls.root.withdraw()
        cls.app = App(cls.root)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.root.destroy()
        except Exception:
            pass

    def _text(self) -> str:
        return self.app.pre_text.get("1.0", "end-1c")

    def test_unknown_hidden_by_default_and_backspace_deletes(self):
        app = self.app
        app.clear_predict()
        self.assertTrue(app.pre_hide_unknown.get())
        for ch in ("a", "7", "space", "b", "backspace", "?", "enter"):
            ev = {"char": ch, "pred": ch if ch != "?" else "a", "conf": 0.9 if ch != "?" else 0.2, "top": [(ch, 0.9), ("b", 0.1)], "time": 0.0, "strength": 1.0}
            app._predict_event_ui(ev)
        self.assertEqual(self._text(), "a7 \n")  # backspace で b が消え、? は出ない
        # チェックを外すと ? が出る
        app.pre_hide_unknown.set(False)
        app._predict_event_ui({"char": "?", "pred": "a", "conf": 0.2, "top": [("a", 0.2)], "time": 0.0, "strength": 1.0})
        self.assertEqual(self._text(), "a7 \n?")

    def test_file_done_does_not_duplicate_text(self):
        app = self.app
        app.clear_predict()
        events = [
            {"char": "h", "pred": "h", "conf": 0.9, "top": [("h", 0.9)], "time": 0.1, "strength": 1.0},
            {"char": "i", "pred": "i", "conf": 0.9, "top": [("i", 0.9)], "time": 0.2, "strength": 1.0},
        ]
        app._file_done_ui(("x.wav", "hi", events))
        self.assertEqual(self._text(), "hi")


if __name__ == "__main__":
    unittest.main(verbosity=2)
