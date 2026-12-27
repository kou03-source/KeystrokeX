"""グローバルキーフックでキーの押下・離鍵時刻を記録する（学習データの正解ラベル用）。"""

from __future__ import annotations

import threading
import time

TARGET_KEYS = (
    [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [str(d) for d in range(10)]
    + ["space", "enter", "backspace"]
)
OTHER = "other"
CLASSES = TARGET_KEYS + [OTHER]


def normalize_key(key) -> tuple[str, str]:
    """pynput の Key / KeyCode を (ラベル, 生の名前) に変換する。

    ラベルは TARGET_KEYS のいずれか、または 'other'。
    """
    ch = getattr(key, "char", None)
    if ch is not None:
        if ch == " ":
            return "space", "space"
        if ch in ("\r", "\n"):
            return "enter", "enter"
        if ch == "\x08":
            return "backspace", "backspace"
        low = ch.lower()
        if len(low) == 1 and ("a" <= low <= "z" or "0" <= low <= "9"):
            return low, ch
        return OTHER, repr(ch)
    name = getattr(key, "name", None) or str(key)
    if name == "space":
        return "space", "space"
    if name in ("enter", "return"):
        return "enter", "enter"
    if name == "backspace":
        return "backspace", "backspace"
    return OTHER, name


class KeyLogger:
    """キーの押下/離鍵を時刻付きで記録する（別スレッドで動作）。"""

    def __init__(self):
        self.events: list[dict] = []
        self._open: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._listener = None
        self.error: str | None = None

    def start(self) -> None:
        from pynput import keyboard

        self.events = []
        self._open = {}

        def on_press(key):
            t = time.perf_counter()
            label, raw = normalize_key(key)
            with self._lock:
                # 同じキーが離される前に再押下されたらキーリピート（長押し）とみなす
                repeat = raw in self._open
                ev = {"key": label, "raw": raw, "press": t, "release": None, "repeat": repeat}
                self.events.append(ev)
                self._open[raw] = ev

        def on_release(key):
            t = time.perf_counter()
            _label, raw = normalize_key(key)
            with self._lock:
                ev = self._open.pop(raw, None)
                if ev is not None:
                    ev["release"] = t

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> list[dict]:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
        with self._lock:
            events = [dict(e) for e in self.events]
        return events

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(e) for e in self.events]
