"""kbd-audio の keytap と同じ考え方（平均波形テンプレートとの相互相関）のベースライン。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import KBD_SAMPLE_RATE, resample
from .collect import list_sessions, load_session
from .features import align_events, onset_strength
from .keylog import CLASSES
from .train import split_by_session

KBD_SR = KBD_SAMPLE_RATE  # 16000 Hz（kbd-audio と同じ）
KEYTAP_WIN_S = 0.300  # kBufferSizeTrain_s
KEYTAP_PRE_S = 0.010


def _extract_session(sess: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    audio = resample(sess["audio"], sess["sr"], KBD_SR)
    events = [e for e in sess["events"] if e.get("press") is not None and e.get("key") in CLASSES and not e.get("repeat")]
    novelty, hop = onset_strength(audio, KBD_SR)
    aligned = align_events(novelty, hop, events, sess.get("audio_t0", 0.0), sr=KBD_SR, anchors=sess.get("anchors"))
    win = int(KEYTAP_WIN_S * KBD_SR)
    pre = int(KEYTAP_PRE_S * KBD_SR)
    X, y = [], []
    for ev in aligned:
        start = ev["onset_sample"] - pre
        w = np.zeros(win, dtype=np.float32)
        a0 = max(start, 0)
        a1 = min(start + win, len(audio))
        if a1 > a0:
            w[a0 - start : a1 - start] = audio[a0:a1]
        w = w - w.mean()
        nrm = float(np.linalg.norm(w))
        if nrm > 1e-6:
            w = w / nrm
        X.append(w)
        y.append(CLASSES.index(ev["key"]))
    if not X:
        return np.zeros((0, win), np.float32), np.zeros(0, np.int64), np.zeros(0, dtype=object)
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64), np.asarray([sess["name"]] * len(y), dtype=object)


def evaluate_template_baseline(session_dirs: list[Path] | None = None, val_fraction: float = 0.2, seed: int = 0, progress=None) -> dict:
    """平均波形テンプレートとの最大相互相関で分類し、val 精度を返す。"""
    dirs = list(session_dirs) if session_dirs is not None else list_sessions()
    Xs, ys, sessions = [], [], []
    for i, d in enumerate(dirs):
        if progress:
            progress(f"[baseline] セッション {i + 1}/{len(dirs)}: {Path(d).name}")
        try:
            sess = load_session(Path(d))
        except Exception:
            continue
        X, y, s = _extract_session(sess)
        if len(y) == 0:
            continue
        Xs.append(X)
        ys.append(y)
        sessions.append(s)
    if not Xs:
        return {"acc": 0.0, "n_val": 0, "n_classes": 0}
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    session = np.concatenate(sessions)
    train_mask, val_mask = split_by_session(session, val_fraction=val_fraction, seed=seed)

    templates = np.zeros((len(CLASSES), X.shape[1]), dtype=np.float32)
    present = []
    for ci in range(len(CLASSES)):
        m = train_mask & (y == ci)
        if m.sum() == 0:
            continue
        t = X[m].mean(axis=0)
        nrm = float(np.linalg.norm(t))
        if nrm > 1e-6:
            templates[ci] = t / nrm
            present.append(ci)
    if not present:
        return {"acc": 0.0, "n_val": 0, "n_classes": 0}
    present = np.asarray(present)
    Xv = X[val_mask]
    yv = y[val_mask]
    n = X.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    T = np.fft.rfft(templates[present], n=nfft, axis=1)  # (C, F)
    lag = int(0.004 * KBD_SR)  # ±4ms のずれを許す
    preds = []
    chunk = 64
    for i in range(0, len(Xv), chunk):
        xb = Xv[i : i + chunk]
        W = np.fft.rfft(xb, n=nfft, axis=1)  # (B, F)
        corr = np.fft.irfft(W[:, None, :] * np.conj(T)[None, :, :], n=nfft, axis=2)  # (B, C, nfft)
        near = np.concatenate([corr[..., : lag + 1], corr[..., -lag:]], axis=2)
        sim = near.max(axis=2)  # (B, C)
        preds.append(present[sim.argmax(axis=1)])
    pred = np.concatenate(preds)
    acc = float((pred == yv).mean()) if len(yv) else 0.0
    return {"acc": acc, "n_val": int(len(yv)), "n_classes": int(len(present)), "n_train": int(train_mask.sum())}
