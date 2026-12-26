"""キー分類用の小型 CNN（PyTorch）。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class KeyNet(nn.Module):
    """入力 (B, 1, n_mels, n_frames) → クラス確率。"""

    def __init__(self, n_classes: int, in_mels: int = 40, in_frames: int = 32, dropout: float = 0.3):
        super().__init__()
        self.in_mels = in_mels
        self.in_frames = in_frames
        self.n_classes = n_classes

        def block(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, in_mels, in_frames)).numel()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(n_flat, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def save_model(path: str | Path, model: KeyNet, metadata: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_classes": model.n_classes,
            "in_mels": model.in_mels,
            "in_frames": model.in_frames,
            "metadata": metadata,
        },
        str(path),
    )


def load_model(path: str | Path) -> tuple[KeyNet, dict]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model = KeyNet(int(ckpt["n_classes"]), int(ckpt["in_mels"]), int(ckpt["in_frames"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("metadata", {})
