"""セッションから学習用のサンプル（メルスペクトログラムとラベル）を抽出する。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import denoise, resample
from .collect import list_sessions, load_session
from .features import SR, align_events, extract_window, log_mel, onset_strength
from .keylog import CLASSES


def extract_session_samples(sess: dict, sr: int = SR, use_denoise: bool = True) -> dict | None:
    """1セッション分のサンプルを抽出する。"""
    audio = sess["audio"]
    if sess["sr"] != sr:
        audio = resample(audio, sess["sr"], sr)
    if use_denoise:
        audio = denoise(audio, sr)
    # キーリピート（長押しによる連続押下）は新しい打鍵音を伴わないので除外する
    events = [e for e in sess["events"] if e.get("press") is not None and e.get("key") in CLASSES and not e.get("repeat")]
    if not events:
        return None
    novelty, hop = onset_strength(audio, sr)
    aligned = align_events(novelty, hop, events, audio_t0=sess.get("audio_t0", 0.0), sr=sr, anchors=sess.get("anchors"))
    # 音がほとんど拾えていない（弱すぎる）イベントはラベルが不正確になるので除く
    strengths_all = np.asarray([ev["onset_strength"] for ev in aligned], dtype=np.float32)
    med = float(np.median(strengths_all)) if len(strengths_all) else 0.0
    keep = strengths_all >= 0.1 * med if med > 0 else np.ones(len(aligned), dtype=bool)
    X, y, strength, times = [], [], [], []
    for ev, k in zip(aligned, keep):
        if not k:
            continue
        w = extract_window(audio, ev["onset_sample"])
        X.append(log_mel(w, sr))
        y.append(CLASSES.index(ev["key"]))
        strength.append(ev["onset_strength"])
        times.append(ev["onset_sample"] / sr)
    if not X:
        return None
    return {
        "X": np.stack(X).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "strength": np.asarray(strength, dtype=np.float32),
        "time": np.asarray(times, dtype=np.float32),
        "session": sess["name"],
        "dropped": int(len(aligned) - len(X)),
    }


def build_dataset(session_dirs: list[Path] | None = None, sr: int = SR, progress=None, use_denoise: bool = True) -> dict:
    """全セッションからデータセットを構築する。"""
    dirs = list(session_dirs) if session_dirs is not None else list_sessions()
    Xs, ys, strengths, times, sessions = [], [], [], [], []
    used = []
    dropped = 0
    for i, d in enumerate(dirs):
        if progress:
            progress(f"セッション {i + 1}/{len(dirs)}: {Path(d).name}")
        try:
            sess = load_session(Path(d))
        except Exception as exc:  # 壊れたセッションは飛ばす
            if progress:
                progress(f"  読み込み失敗のためスキップ: {exc}")
            continue
        res = extract_session_samples(sess, sr=sr, use_denoise=use_denoise)
        if res is None:
            continue
        used.append(Path(d))
        dropped += int(res.get("dropped", 0))
        Xs.append(res["X"])
        ys.append(res["y"])
        strengths.append(res["strength"])
        times.append(res["time"])
        sessions.extend([res["session"]] * len(res["y"]))
    if not Xs:
        return {"X": np.zeros((0, 40, 32), np.float32), "y": np.zeros(0, np.int64), "session": np.array([], dtype=object), "strength": np.zeros(0, np.float32), "time": np.zeros(0, np.float32), "classes": list(CLASSES), "session_dirs": []}
    return {
        "X": np.concatenate(Xs).astype(np.float32),
        "y": np.concatenate(ys).astype(np.int64),
        "strength": np.concatenate(strengths),
        "time": np.concatenate(times),
        "session": np.asarray(sessions, dtype=object),
        "classes": list(CLASSES),
        "session_dirs": used,
        "dropped": dropped,
    }


def class_counts(y: np.ndarray, classes: list[str]) -> dict[str, int]:
    counts = np.bincount(y, minlength=len(classes))
    return {c: int(counts[i]) for i, c in enumerate(classes)}
