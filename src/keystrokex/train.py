"""学習・評価パイプライン（セッション単位の train/val 分割、混同行列と図の保存）。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from .collect import MODELS_DIR, PROJECT_ROOT, list_sessions
from .dataset import build_dataset, class_counts
from .features import FEATURE_PARAMS
from .model import KeyNet, save_model

DOCS_DIR = PROJECT_ROOT / "docs"


def _slugify(text: str) -> str:
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in text.strip()]
    return "".join(keep).strip("_") or "model"


def split_by_session(session: np.ndarray, val_fraction: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """セッション単位で train/val に分ける（同じセッションが両方に入らないようにする）。"""
    names = sorted(set(session.tolist()))
    rng = np.random.RandomState(seed)
    order = np.array(names, dtype=object)[rng.permutation(len(names))]
    if len(names) >= 2:
        n_val = max(1, int(round(len(names) * val_fraction)))
        val_names = set(order[:n_val].tolist())
        val_mask = np.array([s in val_names for s in session])
        return ~val_mask, val_mask
    # セッションが1つしかない場合はサンプル単位で分割（過楽観になるので注意）
    n = len(session)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction)))
    val_mask = np.zeros(n, dtype=bool)
    val_mask[perm[:n_val]] = True
    return ~val_mask, val_mask


def _augment(xb, rng_torch):
    import torch

    out = xb.clone()
    B = out.shape[0]
    # 時間方向のずれ（±2フレーム）
    shifts = torch.randint(-2, 3, (B,), generator=rng_torch)
    for s in (-2, -1, 1, 2):
        m = shifts == s
        if m.any():
            rolled = torch.roll(out[m], shifts=s, dims=3)
            if s > 0:
                rolled[:, :, :, :s] = 0.0
            else:
                rolled[:, :, :, s:] = 0.0
            out[m] = rolled
    # 小さいノイズ
    out = out + torch.randn(out.shape, generator=rng_torch) * 0.05
    # SpecAugment 風のマスク（周波数方向・時間方向）
    for i in range(B):
        if float(torch.rand(1, generator=rng_torch)) < 0.5:
            f0 = int(torch.randint(0, out.shape[2] - 6, (1,), generator=rng_torch))
            out[i, :, f0 : f0 + 6, :] = 0.0
        if float(torch.rand(1, generator=rng_torch)) < 0.5:
            t0 = int(torch.randint(0, out.shape[3] - 4, (1,), generator=rng_torch))
            out[i, :, :, t0 : t0 + 4] = 0.0
    return out


def train_model(
    session_dirs: list[Path] | None = None,
    epochs: int = 80,
    seed: int = 0,
    val_fraction: float = 0.2,
    batch_size: int = 64,
    lr: float = 1e-3,
    keyboard: str | None = None,
    mic: str | None = None,
    model_name: str | None = None,
    denoise: bool = True,
    progress=None,
    out_dir: Path | None = None,
    docs_dir: Path | None = None,
) -> dict:
    """データセットを構築して学習し、モデルと評価結果を保存する。"""
    import torch
    import torch.nn as nn

    def log(msg: str) -> None:
        if progress:
            progress(msg)

    torch.manual_seed(seed)
    rng_torch = torch.Generator().manual_seed(seed)
    try:
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    except Exception:
        pass

    log("データセットを構築中...")
    ds = build_dataset(session_dirs, progress=log, use_denoise=denoise)
    X, y, session = ds["X"], ds["y"], ds["session"]
    classes: list[str] = ds["classes"]
    if len(y) < 20:
        raise RuntimeError(f"学習サンプルが足りません（{len(y)}件）。先に「収集」タブで録音してください。")

    train_mask, val_mask = split_by_session(session, val_fraction=val_fraction, seed=seed)
    if train_mask.sum() == 0 or val_mask.sum() == 0:
        raise RuntimeError("train/val 分割に失敗しました。")
    n_sessions = len(set(session.tolist()))
    if n_sessions < 2:
        log("⚠ セッションが1つだけのため、val は同じセッションからランダム分割しています。精度は過楽観になります（別セッションでの評価を推奨）。")
    Xtr = torch.from_numpy(X[train_mask])[:, None, :, :]
    ytr = torch.from_numpy(y[train_mask])
    Xva = torch.from_numpy(X[val_mask])[:, None, :, :]
    yva = torch.from_numpy(y[val_mask])
    n_train, n_val = len(ytr), len(yva)
    log(f"サンプル数: train={n_train}, val={n_val}（クラス数 {len(classes)}）")
    if ds.get("dropped"):
        log(f"音が弱すぎる等で除外したイベント: {ds['dropped']}件")
    log(f"train セッション: {sorted(set(session[train_mask].tolist()))}")
    log(f"val   セッション: {sorted(set(session[val_mask].tolist()))}")
    log(f"クラス別件数(train): {class_counts(y[train_mask], classes)}")

    model = KeyNet(len(classes), in_mels=FEATURE_PARAMS["n_mels"], in_frames=FEATURE_PARAMS["n_frames"])
    n_params = sum(p.numel() for p in model.parameters())
    log(f"モデル: KeyNet（{n_params:,} パラメータ）")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = -1.0
    best_state = None
    best_epoch = 0
    n_train_batches = max(1, (n_train + batch_size - 1) // batch_size)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=rng_torch)
        total_loss = 0.0
        correct = 0
        for b in range(n_train_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            if len(idx) == 0:
                continue
            xb = _augment(Xtr[idx], rng_torch)
            yb = ytr[idx]
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(idx)
            correct += int((logits.argmax(1) == yb).sum().item())
        sched.step()
        train_loss = total_loss / n_train
        train_acc = correct / n_train

        model.eval()
        with torch.no_grad():
            logits = model(Xva)
            val_loss = float(loss_fn(logits, yva).item())
            pred = logits.argmax(1)
            val_acc = float((pred == yva).float().mean().item())
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(f"epoch {epoch:3d}/{epochs}  train_loss={train_loss:.3f} train_acc={train_acc:.3f}  val_loss={val_loss:.3f} val_acc={val_acc:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    log(f"ベスト val_acc = {best_val:.3f} (epoch {best_epoch})")

    # 最終評価
    with torch.no_grad():
        logits = model(Xva)
        probs = torch.softmax(logits, dim=1).numpy()
        pred = probs.argmax(1)
        yva_np = yva.numpy()
    from sklearn.metrics import classification_report, confusion_matrix

    labels_idx = list(range(len(classes)))
    cm = confusion_matrix(yva_np, pred, labels=labels_idx)
    report = classification_report(yva_np, pred, labels=labels_idx, target_names=classes, zero_division=0, digits=3)
    log("--- validation report ---")
    for line in report.splitlines():
        log(line)

    # キーボード名からファイル名を作る
    kb = keyboard or "unknown-keyboard"
    name = model_name or f"KeystrokeX_{_slugify(kb)}"
    out_dir = Path(out_dir) if out_dir is not None else MODELS_DIR
    model_path = out_dir / f"{name}.pt"
    metadata = {
        "app": f"KeystrokeX {__version__}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "keyboard": kb,
        "mic": mic or "",
        "classes": classes,
        "feature_params": FEATURE_PARAMS,
        "denoise": bool(denoise),
        "val_acc": best_val,
        "best_epoch": best_epoch,
        "epochs": epochs,
        "n_train": n_train,
        "n_val": n_val,
        "val_is_same_session": bool(n_sessions < 2),
        "train_sessions": sorted(set(session[train_mask].tolist())),
        "val_sessions": sorted(set(session[val_mask].tolist())),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    save_model(model_path, model, metadata)
    log(f"モデルを保存: {model_path}")

    # 図とレポートを保存
    docs_dir = Path(docs_dir) if docs_dir is not None else DOCS_DIR
    docs_dir.mkdir(parents=True, exist_ok=True)
    try:
        _save_figures(docs_dir, cm, classes, history, name)
    except Exception as exc:
        log(f"図の保存に失敗（無視して続行）: {exc}")
    with open(docs_dir / f"report_{_slugify(name)}.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=1)

    return {
        "model_path": str(model_path),
        "val_acc": best_val,
        "best_epoch": best_epoch,
        "n_train": n_train,
        "n_val": n_val,
        "classes": classes,
        "confusion_matrix": cm.tolist(),
        "report": report,
        "history": history,
        "keyboard": kb,
    }


def _save_figures(docs_dir: Path, cm, classes: list[str], history: dict, name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 学習曲線
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(docs_dir / f"training_curve_{_slugify(name)}.png", dpi=110)
    plt.close(fig)

    # 混同行列
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"confusion matrix ({name})")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(docs_dir / f"confusion_matrix_{_slugify(name)}.png", dpi=110)
    plt.close(fig)
