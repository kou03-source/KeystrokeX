"""マイク録音・デバイス列挙・音声ファイル I/O（.kbd / .wav）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

# 録音のマスター形式（解析用に高めのサンプルレートで保存する）
SAMPLE_RATE = 44100
# kbd-audio の .kbd 形式（constants.h の kSampleRate = 16000, mono, float32 raw）
KBD_SAMPLE_RATE = 16000


def _sd():
    import sounddevice as sd

    return sd


def list_input_devices() -> list[dict]:
    """入力可能なマイク（ホストAPIごと）を一覧で返す。"""
    sd = _sd()
    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = -1
    hostapis = sd.query_hostapis()
    out = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) <= 0:
            continue
        ha = hostapis[dev["hostapi"]]["name"]
        out.append(
            {
                "index": idx,
                "name": dev["name"],
                "hostapi": ha,
                "channels": int(dev["max_input_channels"]),
                "default_sr": int(dev["default_samplerate"]),
                "is_default": idx == default_in,
            }
        )
    return out


def device_label(dev: dict) -> str:
    mark = " [既定]" if dev.get("is_default") else ""
    return f"{dev['name']} ({dev['hostapi']}){mark}"


class Recorder:
    """マイクから float32 モノラル録音を集める。

    各ブロックの到着時刻を記録し、録音開始時刻 audio_t0（perf_counter 基準）を
    推定する。キーログの時刻と突き合わせてラベル付けに使う。
    """

    def __init__(self, device: int | None = None, samplerate: int = SAMPLE_RATE, blocksize: int = 1024):
        self.device = device
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self._stream = None
        self._blocks: list[np.ndarray] = []
        self._block_times: list[float] = []
        self._lock = threading.Lock()
        self.audio_t0: float | None = None
        self.error: str | None = None
        self._level = 0.0
        self._latency = 0.0
        # 録音中の音声サンプル位置と時刻の対応表 [[t_rel秒, sample], ...]
        # （コールバック取りこぼしでサンプルが飛んでもアライメントを合わせるため）
        self.anchors: list[list[float]] = []

    # --- 状態 ---
    @property
    def is_running(self) -> bool:
        return self._stream is not None

    @property
    def n_samples(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._blocks)

    @property
    def level(self) -> float:
        """直近ブロックの RMS（0〜1 目安）。"""
        return self._level

    # --- 制御 ---
    def start(self) -> None:
        if self._stream is not None:
            return
        sd = _sd()
        self._blocks = []
        self._block_times = []
        self.audio_t0 = None
        self.error = None
        self._level = 0.0
        self.anchors = []

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            now = time.perf_counter()
            with self._lock:
                self._blocks.append(indata[:, 0].copy())
                self._block_times.append(now)
                self._level = float(np.sqrt(np.mean(indata[:, 0] ** 2)))

        stream = sd.InputStream(
            device=self.device,
            samplerate=self.samplerate,
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            callback=callback,
        )
        stream.start()
        self._stream = stream
        try:
            self._latency = float(stream.latency)
        except Exception:
            self._latency = 0.0
        # 最初のブロックが届くまで待って audio_t0 を推定する
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            with self._lock:
                if self._blocks:
                    first_n = len(self._blocks[0])
                    self.audio_t0 = self._block_times[0] - first_n / self.samplerate - float(stream.latency)
                    break
            time.sleep(0.005)

    def stop(self) -> tuple[np.ndarray, float]:
        """録音を止め、(音声配列, audio_t0) を返す。"""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        with self._lock:
            blocks = list(self._blocks)
            times = list(self._block_times)
            t0 = self.audio_t0 if self.audio_t0 is not None else time.perf_counter()
        audio = np.concatenate(blocks).astype(np.float32) if blocks else np.zeros(0, dtype=np.float32)
        # ブロックごとの到着時刻から、サンプル位置↔時刻の対応表を作る
        anchors: list[list[float]] = []
        pos = 0
        for i, (b, t_arrive) in enumerate(zip(blocks, times)):
            if i % 8 == 0 or i == len(blocks) - 1:
                t_start = t_arrive - len(b) / self.samplerate - self._latency - float(t0)
                anchors.append([round(float(t_start), 6), int(pos)])
            pos += len(b)
        self.anchors = anchors
        return audio, float(t0)


def resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or len(audio) == 0:
        return audio.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(audio.astype(np.float64), sr_to // g, sr_from // g).astype(np.float32)


# --- ファイル I/O ---


def save_kbd(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """.kbd 形式（16kHz, mono, float32 raw）で保存する。kbd-audio の record-full と同形式。"""
    a16 = resample(audio, sr, KBD_SAMPLE_RATE)
    np.asarray(a16, dtype=np.float32).tofile(str(path))


def load_kbd(path: str | Path) -> tuple[np.ndarray, int]:
    return np.fromfile(str(path), dtype=np.float32), KBD_SAMPLE_RATE


def save_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    from scipy.io import wavfile

    wavfile.write(str(path), int(sr), np.asarray(audio, dtype=np.float32))


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), int(sr)


def denoise(audio: np.ndarray, sr: int = SAMPLE_RATE, highpass_hz: float = 100.0, noise_percentile: float = 20.0, oversubtract: float = 1.5, floor: float = 0.12) -> np.ndarray:
    """簡易ノイズ除去：100Hz ハイパス＋スペクトルゲート。

    1. 低周波のハム音・風切り音をハイパスフィルタで除去（kbd-audio の cutoff 100Hz に合わせる）
    2. STFT の振幅に対して、エネルギーの低いフレーム（下位 noise_percentile%）から
       周波数ごとの雑音レベルを推定し、ソフトに差し引く（スペクトルサブトラクション）。
    長さは入力と同じになる。
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, istft, sosfiltfilt, stft

    x = np.asarray(audio, dtype=np.float32)
    if len(x) < 2048:
        return x
    try:
        sos = butter(2, highpass_hz, btype="highpass", fs=sr, output="sos")
        x = sosfiltfilt(sos, x).astype(np.float32)
    except Exception:
        pass
    nper = 1024
    nover = nper - 256
    _f, _t, Z = stft(x, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros", padded=True)
    mag = np.abs(Z)
    energy = mag.sum(axis=0)
    k = max(1, int(len(energy) * noise_percentile / 100.0))
    idx = np.argsort(energy)[:k]
    noise = mag[:, idx].mean(axis=1, keepdims=True) + 1e-9
    gain = np.maximum(0.0, 1.0 - oversubtract * noise / (mag + 1e-9))
    gain = np.maximum(gain, floor)
    gain = uniform_filter1d(gain, size=3, axis=1, mode="nearest")
    _t2, y = istft(Z * gain, fs=sr, nperseg=nper, noverlap=nover, boundary="zeros")
    n = len(x)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return y.astype(np.float32)


def denoise_chunked(audio: np.ndarray, sr: int = SAMPLE_RATE, block_s: float = 30.0, margin_s: float = 0.5) -> np.ndarray:
    """長い音声を block_s 秒ごとに分割して denoise する（メモリ使用量を抑える）。"""
    x = np.asarray(audio, dtype=np.float32)
    n = len(x)
    block = int(block_s * sr)
    margin = int(margin_s * sr)
    if n <= block + 2 * margin:
        return denoise(x, sr)
    out = np.empty(n, dtype=np.float32)
    pos = 0
    while pos < n:
        end = min(n, pos + block)
        a0 = max(0, pos - margin)
        a1 = min(n, end + margin)
        seg = denoise(x[a0:a1], sr)
        out[pos:end] = seg[pos - a0 : pos - a0 + (end - pos)]
        pos = end
    return out


AUDIO_EXTS = [".wav", ".kbd", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".wma"]


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """任意の音声ファイル（.wav / .kbd / .mp3 / .flac / .ogg / .m4a など）を読み込み、(モノラル float32, sr) を返す。

    - .kbd は kbd-audio の raw float32 (16kHz mono)
    - その他は soundfile (libsndfile) で読み込む。読めない形式は ffmpeg があれば使う。
    """
    import shutil
    import subprocess
    import tempfile

    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".kbd":
        return load_kbd(p)
    if ext == ".wav":
        try:
            return load_wav(p)
        except Exception:
            pass  # float 以外の特殊な WAV は soundfile に任せる
    err: Exception | None = None
    try:
        import soundfile as sf

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32) if data.shape[1] > 1 else data[:, 0].astype(np.float32)
        return mono, int(sr)
    except Exception as exc:
        err = exc
    ff = shutil.which("ffmpeg")
    if ff:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.wav"
            r = subprocess.run([ff, "-y", "-i", str(p), "-ac", "1", "-f", "wav", str(out)], capture_output=True)
            if r.returncode == 0 and out.exists():
                return load_wav(out)
    raise RuntimeError(f"音声を読み込めません（{ext or '拡張子なし'}）: {err}")
