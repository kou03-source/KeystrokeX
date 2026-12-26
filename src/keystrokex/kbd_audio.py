"""kbd-audio（third_party/kbd-audio）のツールを呼び出すラッパー。

録音形式（.kbd = 16kHz mono float32 raw）は kbd-audio の record-full と互換なので、
KeystrokeX で収集したセッションの audio.kbd をそのまま keytap / keytap3 / view-gui に渡せる。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KBD_DIR = PROJECT_ROOT / "third_party" / "kbd-audio"
BUILD_DIR = KBD_DIR / "build"

TOOL_NAMES = ["record-full", "play-full", "keytap", "keytap2", "keytap3", "keytap-gui", "view-gui", "key-detector"]


def find_tool(name: str) -> Path | None:
    for cand in (BUILD_DIR / f"{name}.exe", BUILD_DIR / name, BUILD_DIR / "bin" / f"{name}.exe", BUILD_DIR / "bin" / name):
        if cand.exists():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def available_tools() -> dict[str, Path]:
    return {n: p for n in TOOL_NAMES if (p := find_tool(n)) is not None}


def run_tool(name: str, args: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    exe = find_tool(name)
    if exe is None:
        raise FileNotFoundError(f"kbd-audio のツール '{name}' が見つかりません。scripts/build_kbd_audio.sh でビルドしてください。")
    return subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def keytap3_on_file(kbd_path: str | Path, data_dir: str | Path | None = None, timeout: float = 300.0) -> str:
    """keytap3（学習データ不要の完全自動推測）を録音ファイルに対して実行し、標準出力を返す。"""
    data = Path(data_dir) if data_dir is not None else KBD_DIR / "data"
    res = run_tool("keytap3", [str(kbd_path), str(data)], timeout=timeout)
    return (res.stdout or "") + (res.stderr or "")
