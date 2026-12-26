"""学習データ収集：タイプ対象の文字列生成とセッション（音声＋ラベル）の保存・読み込み。"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio import SAMPLE_RATE, load_wav, save_kbd, save_wav

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
MODELS_DIR = PROJECT_ROOT / "models"


def generate_lines(n_lines: int = 8, seed: int | None = None) -> list[str]:
    """キーごとのデータを均等に集めるため、a-z とスペースだけのランダムな行を生成する。"""
    rng = random.Random(seed)
    letters = list("abcdefghijklmnopqrstuvwxyz")
    lines = []
    for _ in range(n_lines):
        target_len = rng.randint(30, 42)
        words: list[str] = []
        length = 0
        while length < target_len:
            wl = rng.choice([1, 2, 3, 3, 4, 4, 5, 6])
            words.append("".join(rng.choice(letters) for _ in range(wl)))
            length += wl + 1
        lines.append(" ".join(words))
    return lines


def new_session_dir(base: Path | None = None) -> Path:
    base = Path(base) if base is not None else SESSIONS_DIR
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = base / stamp
    n = 1
    while d.exists():
        d = base / f"{stamp}-{n}"
        n += 1
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_session(
    session_dir: Path,
    audio: np.ndarray,
    sr: int,
    audio_t0: float,
    events: list[dict],
    meta: dict,
) -> Path:
    """音声（WAV + kbd-audio 形式の .kbd）とラベル JSON を保存する。"""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    save_wav(session_dir / "audio.wav", audio, sr)
    save_kbd(session_dir / "audio.kbd", audio, sr)

    ev_out = []
    for e in events:
        p = e.get("press")
        r = e.get("release")
        ev_out.append(
            {
                "key": e.get("key"),
                "raw": e.get("raw"),
                "press": None if p is None else round(float(p - audio_t0), 6),
                "release": None if r is None else round(float(r - audio_t0), 6),
            }
        )
    payload = {
        "version": 1,
        "app": f"KeystrokeX {__version__}",
        "sample_rate": int(sr),
        "n_samples": int(len(audio)),
        "duration_s": round(len(audio) / sr, 3),
        "audio_t0": 0.0,
        "time_base": "relative_to_audio_start",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "meta": meta,
        "events": ev_out,
    }
    with open(session_dir / "events.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return session_dir


def list_sessions(base: Path | None = None) -> list[Path]:
    base = Path(base) if base is not None else SESSIONS_DIR
    if not base.exists():
        return []
    out = []
    for d in sorted(base.iterdir()):
        if d.is_dir() and (d / "events.json").exists() and ((d / "audio.wav").exists() or (d / "audio.kbd").exists()):
            out.append(d)
    return out


def load_session(session_dir: Path) -> dict:
    """セッションを読み込み、音声とイベントを返す。"""
    session_dir = Path(session_dir)
    with open(session_dir / "events.json", encoding="utf-8") as f:
        meta = json.load(f)
    wav = session_dir / "audio.wav"
    if wav.exists():
        audio, sr = load_wav(wav)
    else:
        from .audio import load_kbd

        audio, sr = load_kbd(session_dir / "audio.kbd")
    return {
        "dir": session_dir,
        "name": session_dir.name,
        "audio": audio,
        "sr": int(meta.get("sample_rate", sr)),
        "audio_t0": float(meta.get("audio_t0", 0.0)),
        "events": meta.get("events", []),
        "meta": meta.get("meta", {}),
        "payload": meta,
    }
