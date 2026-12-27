"""合成打鍵音で収集→学習→推論→ベースラインの一連の流れを検証するスモークテスト。"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from keystrokex.baseline import evaluate_template_baseline  # noqa: E402
from keystrokex.collect import save_session  # noqa: E402
from keystrokex.dataset import build_dataset  # noqa: E402
from keystrokex.features import SR  # noqa: E402
from keystrokex.keylog import TARGET_KEYS  # noqa: E402
from keystrokex.predict import Predictor  # noqa: E402
from keystrokex.train import train_model  # noqa: E402


def synth_key(rng: np.random.Generator, key: str) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    n = int(0.06 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    # キーごとに重ならないよう、対数等間隔にした共振周波数（300Hz〜9000Hz）
    idx = TARGET_KEYS.index(key)
    f0 = 300.0 * (30.0 ** (idx / max(1, len(TARGET_KEYS) - 1)))
    sos = butter(4, [f0 * 0.93, min(f0 * 1.07, SR / 2 * 0.98)], btype="band", fs=SR, output="sos")
    sig = sosfilt(sos, noise) * np.exp(-t / 0.012)
    sig += 0.3 * noise * np.exp(-t / 0.005)
    return (sig / (np.abs(sig).max() + 1e-9) * 0.3).astype(np.float32)


def make_session(dirpath: Path, keys_seq: list[str], rng: np.random.Generator) -> None:
    dur = 1.0 + len(keys_seq) * 0.25 + 0.5
    audio = rng.standard_normal(int(dur * SR)).astype(np.float32) * 0.001
    events = []
    t = 0.6
    for k in keys_seq:
        sig = synth_key(rng, k)
        i = int(t * SR)
        audio[i : i + len(sig)] += sig
        events.append({"key": k, "raw": k, "press": t, "release": t + 0.06})
        t += 0.22 + float(rng.uniform(-0.02, 0.03))
    save_session(dirpath, audio, SR, 0.0, events, {"keyboard": "synth", "mic": "synth"})


def main() -> int:
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="keystrokex_smoke_"))
    print("temp:", tmp)
    dirs = []
    for s in range(4):
        seq = [TARGET_KEYS[i] for i in rng.integers(0, len(TARGET_KEYS), 160)]
        d = tmp / f"synth{s}"
        make_session(d, seq, rng)
        dirs.append(d)

    ds = build_dataset(dirs)
    print("dataset:", ds["X"].shape, "classes:", len(ds["classes"]), "sessions:", len(set(ds["session"].tolist())))

    res = train_model(session_dirs=dirs, epochs=25, out_dir=tmp / "models", docs_dir=tmp / "docs", keyboard="synth")
    print("val_acc:", res["val_acc"])

    pred = Predictor(res["model_path"], threshold=0.0)
    text, events = pred.predict_file(dirs[-1] / "audio.wav")
    print("predicted events:", len(events), "text[:60]:", repr(text[:60]))

    base = evaluate_template_baseline(session_dirs=dirs)
    print("baseline:", base)
    assert ds["X"].shape[0] > 500
    assert res["val_acc"] > 0.5, "合成データで val_acc が低すぎる"
    assert len(events) > 80
    print("SMOKE TEST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
