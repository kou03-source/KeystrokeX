"""打鍵音の特徴量抽出（対数メルスペクトログラム）とオンセット検出・アライメント。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# --- 特徴量パラメータ（モデルファイルにも保存する） ---
SR = 44100
N_FFT = 1024
HOP = 96  # 約2.2ms
N_MELS = 40
N_FRAMES = 32
WIN_SAMPLES = N_FFT + (N_FRAMES - 1) * HOP  # 4000サンプル（約90.7ms）
PRE_SAMPLES = 706  # オンセットの16ms前から切り出す
FMIN = 150.0
FMAX = 11000.0
# オンセット強調関数のフレーム設定（onset_strength と frame_energy_db で共通）
ONSET_HOP_MS = 2.0
ONSET_WIN_MS = 10.0

FEATURE_PARAMS = {
    "sr": SR,
    "n_fft": N_FFT,
    "hop": HOP,
    "n_mels": N_MELS,
    "n_frames": N_FRAMES,
    "pre_samples": PRE_SAMPLES,
    "fmin": FMIN,
    "fmax": FMAX,
}


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    """三角メルフィルタバンク (n_mels, n_fft//2+1)。"""
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for j in range(left, min(center, n_bins)):
            fb[i, j] = (j - left) / max(center - left, 1)
        for j in range(center, min(right, n_bins)):
            fb[i, j] = (right - j) / max(right - center, 1)
    return fb


@lru_cache(maxsize=8)
def _hann(n: int) -> np.ndarray:
    return np.hanning(n).astype(np.float32)


def log_mel(samples: np.ndarray, sr: int = SR) -> np.ndarray:
    """1 ウィンドウ（長さ WIN_SAMPLES を想定）の対数メルスペクトログラム (N_MELS, N_FRAMES)。

    ゲインの違いに鈍感にするため、ウィンドウごとに平均0・分散1へ正規化する。
    """
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < WIN_SAMPLES:
        x = np.pad(x, (0, WIN_SAMPLES - len(x)))
    elif len(x) > WIN_SAMPLES:
        x = x[:WIN_SAMPLES]
    idx = np.arange(N_FRAMES)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = x[idx] * _hann(N_FFT)[None, :]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ mel_filterbank(sr, N_FFT, N_MELS, FMIN, FMAX).T  # (N_FRAMES, N_MELS)
    lm = np.log(mel + 1e-8).T.astype(np.float32)  # (N_MELS, N_FRAMES)
    lm = (lm - lm.mean()) / (lm.std() + 1e-6)
    return lm


def extract_window(audio: np.ndarray, onset_sample: int, pre: int = PRE_SAMPLES, win: int = WIN_SAMPLES) -> np.ndarray:
    """オンセット位置を基準に長さ win の波形を切り出す（範囲外はゼロ詰め）。"""
    start = int(onset_sample) - int(pre)
    out = np.zeros(win, dtype=np.float32)
    a0 = max(start, 0)
    a1 = min(start + win, len(audio))
    if a1 > a0:
        out[a0 - start : a1 - start] = audio[a0:a1]
    return out


def onset_strength(audio: np.ndarray, sr: int = SR, hop_ms: float = ONSET_HOP_MS, win_ms: float = ONSET_WIN_MS) -> tuple[np.ndarray, int]:
    """スペクトルフラックスによるオンセット強調関数を返す。

    戻り値: (novelty[frames], hop_samples)。frame k はサンプル k*hop 付近の変化量。
    """
    x = np.asarray(audio, dtype=np.float32)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(64, int(round(sr * win_ms / 1000.0)))
    if len(x) < win:
        return np.zeros(0, dtype=np.float32), hop
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = x[idx] * _hann(win)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    # 対数圧縮で大きな音に引っ張られにくくする
    logmag = np.log1p(mag * 10.0)
    flux = np.zeros(n_frames, dtype=np.float32)
    flux[1:] = np.maximum(0.0, logmag[1:] - logmag[:-1]).sum(axis=1)
    # 3フレームの移動平均でならす
    if n_frames >= 3:
        kernel = np.ones(3, dtype=np.float32) / 3.0
        flux = np.convolve(flux, kernel, mode="same")
    return flux, hop


def frame_energy_db(audio: np.ndarray, sr: int = SR, hop_ms: float = ONSET_HOP_MS, win_ms: float = ONSET_WIN_MS) -> np.ndarray:
    """onset_strength と同じフレーム分割で、フレームごとの音量（RMS, dBFS）を返す。

    無入力時のノイズを打鍵と誤認しないためのゲートに使う。
    """
    x = np.asarray(audio, dtype=np.float32)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(64, int(round(sr * win_ms / 1000.0)))
    if len(x) < win:
        return np.zeros(0, dtype=np.float32)
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = x[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def pick_onsets(
    novelty: np.ndarray,
    hop: int,
    sr: int = SR,
    min_dist_ms: float = 40.0,
    k_mad: float = 4.0,
    abs_floor_ratio: float = 0.08,
    energy_db: np.ndarray | None = None,
    gate_db: float = 9.0,
    abs_floor_db: float = -55.0,
) -> np.ndarray:
    """novelty からオンセットのフレーム番号を返す（適応しきい値＋ピーク検出＋音量ゲート）。

    energy_db を渡すと、そのフレームの音量が「局所中央値 + gate_db」かつ abs_floor_db を
    超えている場所だけをオンセットとみなす（無入力時のノイズによる誤検出を防ぐ）。
    """
    if len(novelty) == 0:
        return np.zeros(0, dtype=int)
    from scipy.ndimage import median_filter, uniform_filter1d

    n = len(novelty)
    local_med = median_filter(novelty, size=251, mode="nearest")
    local_dev = uniform_filter1d(np.abs(novelty - local_med), size=251, mode="nearest")
    thr = local_med + k_mad * local_dev
    thr = np.maximum(thr, novelty.max() * abs_floor_ratio)
    energy_ok = None
    if energy_db is not None and len(energy_db) == n:
        local_med_db = median_filter(energy_db, size=251, mode="nearest")
        ok = (energy_db > local_med_db + gate_db) & (energy_db > abs_floor_db)
        # ピークの近傍（±2フレーム）にゲートを満たすフレームがあれば通す
        energy_ok = uniform_filter1d(ok.astype(np.float32), size=5, mode="nearest") > 0
    min_dist = max(1, int(round(min_dist_ms / 1000.0 * sr / hop)))
    peaks = []
    i = 1
    while i < n - 1:
        if novelty[i] > thr[i] and novelty[i] >= novelty[i - 1] and novelty[i] > novelty[i + 1]:
            if energy_ok is not None and not energy_ok[i]:
                i += 1
                continue
            lo = max(0, i - min_dist // 2)
            hi = min(n, i + min_dist // 2 + 1)
            if novelty[i] >= novelty[lo:hi].max():
                peaks.append(i)
                i += min_dist
                continue
        i += 1
    return np.asarray(peaks, dtype=int)


def align_events(
    novelty: np.ndarray,
    hop: int,
    events: list[dict],
    audio_t0: float,
    sr: int = SR,
    max_offset_ms: float = 150.0,
    refine_ms: float = 16.0,
    anchors: list | None = None,
) -> list[dict]:
    """キーイベント時刻と音声のオンセットを対応付ける。

    1. イベント時刻をサンプル位置に換算（anchors があればサンプル↔時刻の対応表から補間）
    2. 全体の時間ずれ δ を novelty の和が最大になるよう探索
    3. 各イベントごとに δ の周辺 ±refine_ms で novelty のピークに合わせる

    戻り値: 各イベントに onset_frame / onset_sample / onset_strength を追加したリスト。
    """
    n_frames = len(novelty)
    out = []
    if n_frames == 0:
        return out
    rel = np.array([e["press"] - audio_t0 for e in events], dtype=np.float64)
    if anchors is not None and len(anchors) >= 2:
        at = np.array([a[0] for a in anchors], dtype=np.float64)
        asamp = np.array([a[1] for a in anchors], dtype=np.float64)
        order = np.argsort(at)
        ev_frames = np.interp(rel, at[order], asamp[order]) / hop
    else:
        ev_frames = (rel * sr) / hop
    max_off_frames = max(1, int(round(max_offset_ms / 1000.0 * sr / hop)))
    best_off, best_score = 0, -1.0
    for off in range(-max_off_frames, max_off_frames + 1, 2):
        f = np.rint(ev_frames + off).astype(int)
        valid = (f >= 0) & (f < n_frames)
        if not valid.any():
            continue
        score = float(novelty[f[valid]].sum())
        if score > best_score:
            best_score, best_off = score, off
    refine = max(1, int(round(refine_ms / 1000.0 * sr / hop)))
    for e, f0 in zip(events, ev_frames):
        c = int(round(f0 + best_off))
        lo = max(0, c - refine)
        hi = min(n_frames, c + refine + 1)
        if hi > lo:
            p = lo + int(np.argmax(novelty[lo:hi]))
            strength = float(novelty[p])
        else:
            p, strength = min(max(c, 0), max(n_frames - 1, 0)), 0.0
        item = dict(e)
        item["onset_frame"] = int(p)
        item["onset_sample"] = int(p * hop)
        item["onset_strength"] = strength
        out.append(item)
    return out
