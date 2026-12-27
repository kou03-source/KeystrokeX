"""学習済みモデルによる推論（ファイル一括 / マイクからのリアルタイム）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE, denoise, denoise_chunked, load_audio, resample
from .features import PRE_SAMPLES, SR, WIN_SAMPLES, extract_window, frame_energy_db, log_mel, onset_strength, pick_onsets
from .model import load_model


def display_char(c: str) -> str:
    return {"space": " ", "enter": "\n", "other": "·", "backspace": "⌫"}.get(c, c)


class Predictor:
    """モデルを読み込んでキー分類を行う。"""

    def __init__(self, model_path: str | Path, threshold: float = 0.5):
        self.model_path = str(model_path)
        self.model, self.metadata = load_model(model_path)
        self.classes: list[str] = list(self.metadata.get("classes", []))
        self.threshold = float(threshold)
        self.sr = SR
        self.pre_samples = PRE_SAMPLES
        self.win_samples = WIN_SAMPLES
        self.denoise = bool(self.metadata.get("denoise", True))

    @property
    def keyboard(self) -> str:
        return str(self.metadata.get("keyboard", ""))

    def classify_windows(self, windows: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(np.asarray(windows, dtype=np.float32))[:, None, :, :]
            return torch.softmax(self.model(x), dim=1).numpy()

    def _event_from_probs(self, probs: np.ndarray, onset_sample: int, strength: float) -> dict:
        order = np.argsort(probs)[::-1][:3]
        top = [(self.classes[int(i)], float(probs[int(i)])) for i in order]
        best, conf = top[0]
        char = best if conf >= self.threshold else "?"
        return {
            "onset": int(onset_sample),
            "time": float(onset_sample / self.sr),
            "char": char,
            "pred": best,
            "conf": conf,
            "top": top,
            "strength": float(strength),
        }

    def predict_audio(self, audio: np.ndarray, sr: int = SAMPLE_RATE, k_mad: float = 4.0, min_dist_ms: float = 40.0, floor_ratio: float = 0.08, chunk_s: float = 30.0, gate_db: float = 9.0, abs_floor_db: float = -55.0) -> list[dict]:
        """録音全体からオンセットを検出し、各打鍵を分類してイベント列を返す。

        長いファイルでもメモリを沢山使わないよう、chunk_s 秒ごとに分割して処理する。
        """
        if sr != self.sr:
            audio = resample(audio, sr, self.sr)
        audio = np.asarray(audio, dtype=np.float32)
        if self.denoise:
            audio = denoise_chunked(audio, self.sr)
        total = len(audio)
        onsets: list[tuple[int, float]] = []
        chunk = int(chunk_s * self.sr)
        if total <= chunk + self.sr:
            novelty, hop = onset_strength(audio, self.sr)
            energy = frame_energy_db(audio, self.sr)
            peaks = pick_onsets(novelty, hop, self.sr, min_dist_ms=min_dist_ms, k_mad=k_mad, abs_floor_ratio=floor_ratio, energy_db=energy, gate_db=gate_db, abs_floor_db=abs_floor_db)
            onsets = [(int(p * hop), float(novelty[p])) for p in peaks]
        else:
            margin = self.sr  # 境界の影響を避けるため前後に1秒の余白
            pos = 0
            while pos < total:
                end = min(total, pos + chunk)
                seg_start = max(0, pos - margin)
                seg_end = min(total, end + margin)
                seg = audio[seg_start:seg_end]
                novelty, hop = onset_strength(seg, self.sr)
                energy = frame_energy_db(seg, self.sr)
                peaks = pick_onsets(novelty, hop, self.sr, min_dist_ms=min_dist_ms, k_mad=k_mad, abs_floor_ratio=floor_ratio, energy_db=energy, gate_db=gate_db, abs_floor_db=abs_floor_db)
                for p in peaks:
                    s_abs = seg_start + int(p * hop)
                    if pos <= s_abs < end:
                        onsets.append((s_abs, float(novelty[p])))
                pos = end
        if not onsets:
            return []
        wins = np.stack([log_mel(extract_window(audio, s, self.pre_samples, self.win_samples), self.sr) for s, _ in onsets])
        probs = self.classify_windows(wins)
        return [self._event_from_probs(pr, s, st) for (s, st), pr in zip(onsets, probs)]

    def predict_file(self, path: str | Path, **kwargs) -> tuple[str, list[dict]]:
        audio, sr = load_audio(path)
        events = self.predict_audio(audio, sr, **kwargs)
        return "".join(display_char(e["char"]) for e in events), events


class LivePredictor:
    """マイク入力を監視してオンセットごとに分類結果をコールバックする。"""

    def __init__(self, predictor: Predictor, device: int | None = None, on_event=None, on_error=None, samplerate: int | None = None):
        self.predictor = predictor
        self.device = device
        self.on_event = on_event
        self.on_error = on_error
        self.samplerate = int(samplerate) if samplerate else None
        self._stream = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0
        self._total = 0
        self._processed = 0
        self._level = 0.0
        self.error: str | None = None
        self._thread_gen = 0
        self.k_mad = 4.0
        self.min_dist_ms = 40.0
        self.floor_ratio = 0.08
        self.gate_db = 9.0
        self.abs_floor_db = -55.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def level(self) -> float:
        return self._level

    def _callback(self, indata, frames, time_info, status):  # noqa: ARG002
        block = indata[:, 0].copy()
        with self._lock:
            self._buf = np.concatenate([self._buf, block])
            self._total += frames
            self._level = float(np.sqrt(np.mean(block ** 2)))
            keep = int(self.samplerate * 2.5)
            if len(self._buf) > keep:
                cut = len(self._buf) - keep
                self._buf = self._buf[cut:]
                self._buf_start += cut

    def start(self) -> None:
        import sounddevice as sd

        if self._running:
            return
        if not self.samplerate:
            self.samplerate = int(sd.query_devices(self.device)["default_samplerate"])
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0
        self._total = 0
        self._processed = 0
        self._thread_gen += 1
        self.error = None
        self._stream = sd.InputStream(
            device=self.device, samplerate=self.samplerate, channels=1, dtype="float32", blocksize=1024, callback=self._callback
        )
        self._stream.start()
        self._running = True
        self._thread = threading.Thread(target=self._loop, args=(self._thread_gen,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _loop(self, gen: int = 0) -> None:
        sr = self.samplerate
        target = SR
        ratio = target / sr
        after = self.predictor.win_samples - self.predictor.pre_samples  # 未来の音声がこれだけ必要
        while self._running and gen == self._thread_gen:
            time.sleep(0.04)
            try:
                with self._lock:
                    if len(self._buf) < int(0.25 * sr):
                        continue
                    buf = self._buf.copy()
                    buf_start = self._buf_start
                    total = self._total
                if sr != target:
                    buf = resample(buf, sr, target)
                if self.predictor.denoise:
                    buf = denoise(buf, target)
                start44 = int(round(buf_start * ratio))
                total44 = int(round(total * ratio))
                novelty, hop = onset_strength(buf, target)
                energy = frame_energy_db(buf, target)
                peaks = pick_onsets(
                    novelty,
                    hop,
                    target,
                    min_dist_ms=self.min_dist_ms,
                    k_mad=self.k_mad,
                    abs_floor_ratio=self.floor_ratio,
                    energy_db=energy,
                    gate_db=self.gate_db,
                    abs_floor_db=self.abs_floor_db,
                )
                for p in peaks:
                    onset_abs = start44 + int(p) * hop
                    if onset_abs <= self._processed:
                        continue
                    if onset_abs + after > total44:
                        continue  # 未来の音声を待つ
                    onset_local = onset_abs - start44
                    if onset_local - self.predictor.pre_samples < 0:
                        # バッファ先頭付近のピークは切り出せないので諦める（再評価を防ぐ）
                        self._processed = max(self._processed, onset_abs)
                        continue
                    w = extract_window(buf, onset_local, self.predictor.pre_samples, self.predictor.win_samples)
                    lm = log_mel(w, target)
                    probs = self.predictor.classify_windows(lm[None, :, :])[0]
                    ev = self.predictor._event_from_probs(probs, onset_abs, float(novelty[p]))
                    self._processed = max(self._processed, onset_abs)
                    if self.on_event:
                        self.on_event(ev)
            except Exception as exc:  # ループは止めない
                self.error = str(exc)
                if self.on_error:
                    self.on_error(exc)
                time.sleep(0.2)
