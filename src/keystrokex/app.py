"""KeystrokeX の GUI（tkinter）。収集 / 学習 / 推論 / 情報 の4タブ。"""

from __future__ import annotations

import os
import queue
import socket
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import APP_NAME, __version__
from .audio import SAMPLE_RATE, Recorder, device_label, list_input_devices
from .collect import MODES, MODE_LABELS, MODELS_DIR, SESSIONS_DIR, generate_lines, list_sessions, new_session_dir, save_session
from .keylog import TARGET_KEYS, KeyLogger
from .predict import LivePredictor, Predictor, display_char

FONT = "Yu Gothic UI"


def _font(size: int = 10, bold: bool = False):
    return (FONT, size, "bold") if bold else (FONT, size)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f"{APP_NAME} {__version__}")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1000, max(760, sw - 60)), min(780, max(560, sh - 90))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2 - 20)}")
        root.minsize(820, 560)

        self.q: queue.Queue = queue.Queue()
        self.devices: list[dict] = []

        # 収集用
        self.collector: dict | None = None
        self.collect_lock = threading.Lock()

        # 推論用
        self.predictor: Predictor | None = None
        self.live: LivePredictor | None = None

        # 学習用
        self.training = False

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=(6, 0))

        self.tab_collect = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        self.tab_predict = ttk.Frame(self.notebook)
        self.tab_info = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_collect, text=" 収集 ")
        self.notebook.add(self.tab_train, text=" 学習 ")
        self.notebook.add(self.tab_predict, text=" 推論 ")
        self.notebook.add(self.tab_info, text=" 情報 ")

        self.status = tk.StringVar(value="準備完了")
        bar = ttk.Label(root, textvariable=self.status, anchor="w", padding=(8, 4))
        bar.pack(fill="x", side="bottom")

        self._build_collect_tab()
        self._build_train_tab()
        self._build_predict_tab()
        self._build_info_tab()

        self.refresh_devices()
        self.refresh_sessions()
        self.refresh_models()
        self.root.after(50, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- 共通 ----------
    def refresh_devices(self) -> None:
        try:
            self.devices = list_input_devices()
        except Exception as exc:
            self.devices = []
            self.status.set(f"デバイス列挙に失敗: {exc}")
        labels = [device_label(d) for d in self.devices]
        for combo in (self.col_mic, self.pre_mic):
            combo["values"] = labels
            if labels:
                # 既定のマイクを選択
                idx = next((i for i, d in enumerate(self.devices) if d.get("is_default")), 0)
                if not combo.current() >= 0:
                    combo.current(idx)

    def _selected_device(self, combo: ttk.Combobox) -> int | None:
        i = combo.current()
        if 0 <= i < len(self.devices):
            return int(self.devices[i]["index"])
        return None

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                try:
                    if kind == "collect_tick":
                        self._collect_tick_ui(payload)
                    elif kind == "collect_done":
                        self._collect_done_ui(payload)
                    elif kind == "train_log":
                        self._train_log_ui(payload)
                    elif kind == "train_done":
                        self._train_done_ui(payload)
                    elif kind == "predict_event":
                        self._predict_event_ui(payload)
                    elif kind == "file_done":
                        self._file_done_ui(payload)
                    elif kind == "file_error":
                        self._file_error_ui(payload)
                    elif kind == "info":
                        self.status.set(str(payload))
                    elif kind == "error":
                        messagebox.showerror(APP_NAME, str(payload))
                except Exception as exc:  # 1件の失敗でUIループを止めない
                    self.status.set(f"UI更新エラー: {exc}")
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _on_close(self) -> None:
        try:
            if self.live is not None:
                self.live.stop()
            if self.collector is not None:
                self.stop_collect()
        except Exception:
            pass
        self.root.destroy()

    # ---------- 収集タブ ----------
    def _build_collect_tab(self) -> None:
        f = self.tab_collect
        top = ttk.Frame(f, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="マイク:", font=_font(10)).grid(row=0, column=0, sticky="w")
        self.col_mic = ttk.Combobox(top, width=52, state="readonly")
        self.col_mic.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Button(top, text="更新", command=self.refresh_devices).grid(row=0, column=2, padx=2)
        ttk.Label(top, text="キーボード名:", font=_font(10)).grid(row=0, column=3, sticky="w", padx=(12, 0))
        self.kb_name = tk.StringVar(value=f"内蔵キーボード ({socket.gethostname()})")
        ttk.Entry(top, textvariable=self.kb_name, width=26).grid(row=0, column=4, sticky="w", padx=4)

        row2 = ttk.Frame(f, padding=(8, 0, 8, 4))
        row2.pack(fill="x")
        self.col_start_btn = ttk.Button(row2, text="収集開始", command=self.start_collect)
        self.col_start_btn.pack(side="left")
        self.col_stop_btn = ttk.Button(row2, text="停止", command=self.stop_collect, state="disabled")
        self.col_stop_btn.pack(side="left", padx=6)
        ttk.Label(row2, text="行数:", font=_font(10)).pack(side="left", padx=(14, 2))
        self.col_lines_var = tk.IntVar(value=10)
        ttk.Spinbox(row2, from_=1, to=50, width=5, textvariable=self.col_lines_var).pack(side="left")
        self.col_state = tk.StringVar(value="停止中")
        ttk.Label(row2, textvariable=self.col_state, font=_font(10, True)).pack(side="left", padx=16)
        self.col_level = ttk.Progressbar(row2, length=140, maximum=1.0)
        self.col_level.pack(side="right")
        ttk.Label(row2, text="音量", font=_font(9)).pack(side="right", padx=4)

        row_mode = ttk.Frame(f, padding=(8, 0, 8, 2))
        row_mode.pack(fill="x")
        ttk.Label(row_mode, text="収集モード:", font=_font(10)).pack(side="left")
        self.col_mode = ttk.Combobox(row_mode, width=14, state="readonly", values=[label for _, label in MODES])
        self.col_mode.current(0)
        self.col_mode.pack(side="left", padx=4)
        self.col_mode.bind("<<ComboboxSelected>>", lambda _e: self._update_mode_widgets())
        self.col_key_lbl = ttk.Label(row_mode, text="対象キー:", font=_font(10))
        self.col_key_lbl.pack(side="left", padx=(14, 2))
        self.col_key = ttk.Combobox(row_mode, width=10, state="readonly", values=[chr(c) for c in range(ord("a"), ord("z") + 1)] + [str(d) for d in range(10)] + ["space", "enter", "backspace"])
        self.col_key.current(0)
        self.col_key.pack(side="left", padx=4)
        self.col_mode_hint = tk.StringVar(value="")
        ttk.Label(row_mode, textvariable=self.col_mode_hint, font=_font(9), foreground="#555").pack(side="left", padx=10)
        self._update_mode_widgets()

        box = ttk.LabelFrame(f, text=" 表示された文字列をそのまま入力してください（Enter で次の行へ） ", padding=10)
        box.pack(fill="x", padx=8, pady=6)
        self.col_progress = tk.StringVar(value="行 0 / 0")
        ttk.Label(box, textvariable=self.col_progress, font=_font(10)).pack(anchor="w")
        self.col_target = tk.StringVar(value="「収集開始」を押すと、ここに入力する文字列が表示されます。")
        tk.Label(box, textvariable=self.col_target, font=_font(20, True), wraplength=920, justify="left", fg="#103a6e").pack(anchor="w", pady=8)
        self.col_entry = ttk.Entry(box, font=_font(18))
        self.col_entry.pack(fill="x", pady=(4, 0))
        self.col_entry.bind("<Return>", self._on_entry_return)
        self.col_entry.configure(state="disabled")
        self.col_feedback = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.col_feedback, font=_font(10)).pack(anchor="w", pady=(4, 0))

        bottom = ttk.LabelFrame(f, text=" 収集状況 ", padding=6)
        bottom.pack(fill="both", expand=True, padx=8, pady=6)
        self.col_counts = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.col_counts, font=("Consolas", 10), justify="left").pack(anchor="nw")
        self.col_log = tk.Text(bottom, height=6, font=("Consolas", 9), state="disabled")
        self.col_log.pack(fill="both", expand=True, pady=(6, 0))

    def _col_log(self, msg: str) -> None:
        self.col_log.configure(state="normal")
        self.col_log.insert("end", f"{time.strftime('%H:%M:%S')} {msg}\n")
        self.col_log.see("end")
        self.col_log.configure(state="disabled")

    def _update_mode_widgets(self) -> None:
        mode = self._collect_mode()
        state = "readonly" if mode == "key" else "disabled"
        self.col_key.configure(state=state)
        hints = {
            "words": "打ちやすい英単語を並べた行（普段の文章に近いデータ）",
            "sentences": "短い英文（文章）",
            "digits": "数字とスペースの行（0-9 のデータを集める）",
            "key": "選んだキーを繰り返し押す行（backspace は打った後に Backspace で消す）",
            "random": "a-z をランダムに並べた行（キーごとの件数を均等に集める）",
        }
        self.col_mode_hint.set(hints.get(mode, ""))

    def _collect_mode(self) -> str:
        i = self.col_mode.current()
        return MODES[i][0] if 0 <= i < len(MODES) else "random"

    def start_collect(self) -> None:
        if self.collector is not None:
            return
        dev = self._selected_device(self.col_mic)
        n_lines = int(self.col_lines_var.get() or 10)
        mode = self._collect_mode()
        key = self.col_key.get() if mode == "key" else None
        lines = generate_lines(n_lines, mode=mode, key=key)
        recorder = Recorder(device=dev)
        keylog = KeyLogger()
        try:
            recorder.start()
            if recorder.audio_t0 is None:
                raise RuntimeError("マイクから音声が届きませんでした（デバイスを確認してください）")
            keylog.start()
        except Exception as exc:
            try:
                recorder.stop()
            except Exception:
                pass
            messagebox.showerror(APP_NAME, f"録音を開始できません: {exc}")
            return
        mic_label = self.col_mic.get()
        self.collector = {
            "recorder": recorder,
            "keylog": keylog,
            "lines": lines,
            "idx": 0,
            "typed": [],
            "ok": [],
            "t_start": time.perf_counter(),
            "session_dir": new_session_dir(),
            "mic": mic_label,
            "mode": mode,
            "target_key": key,
            "last_snapshot": 0,
        }
        self.col_start_btn.configure(state="disabled")
        self.col_stop_btn.configure(state="normal")
        self.col_entry.configure(state="normal")
        self.col_entry.focus_set()
        self.col_state.set("録音中")
        self.col_feedback.set("")
        c = self.collector
        self._col_log(f"収集開始: マイク={mic_label}, モード={MODE_LABELS.get(c['mode'], c['mode'])}" + (f"({c['target_key']})" if c.get("target_key") else "") + f", {len(c['lines'])}行, 保存先={c['session_dir'].name}")
        self._show_collect_line()
        self.root.after(100, self._collect_tick)

    def _show_collect_line(self) -> None:
        c = self.collector
        if c is None:
            return
        if c["idx"] < len(c["lines"]):
            self.col_target.set(c["lines"][c["idx"]])
            self.col_progress.set(f"行 {c['idx'] + 1} / {len(c['lines'])}")
            if c.get("mode") == "key" and c.get("target_key") == "backspace":
                self.col_feedback.set("この行を打ったら、Backspace で全部消してから Enter")
            self.col_entry.delete(0, "end")
            self.col_entry.focus_set()
        else:
            self.col_target.set("完了しました")

    def _on_entry_return(self, event=None):  # noqa: ARG002
        c = self.collector
        if c is None:
            return "break"
        typed = self.col_entry.get()
        if c["idx"] < len(c["lines"]):
            target = c["lines"][c["idx"]]
            if c.get("mode") == "key" and c.get("target_key") == "backspace":
                # Backspace の練習：打ってから全部消すので、空か目標と一致なら OK
                ok = typed == "" or typed == target
            else:
                ok = typed == target
            c["typed"].append(typed)
            c["ok"].append(ok)
            if c.get("mode") == "key" and c.get("target_key") == "backspace":
                feedback = "OK" if ok else "Backspace で消してから Enter してください"
            else:
                feedback = "OK" if ok else f"不一致（記録は継続）: 期待={target!r} 入力={typed!r}"
            c["idx"] += 1
            self._show_collect_line()
            # _show_collect_line が練習用のヒントを上書きするので、結果はその後に出す
            if c["idx"] < len(c["lines"]):
                self.col_feedback.set(feedback)
        else:
            self._show_collect_line()
        if c["idx"] >= len(c["lines"]):
            self.root.after(200, self.stop_collect)
        return "break"

    def _collect_tick(self) -> None:
        c = self.collector
        if c is None:
            return
        rec: Recorder = c["recorder"]
        now = time.perf_counter()
        events = c["keylog"].snapshot()
        counts = {k: 0 for k in TARGET_KEYS}
        other = 0
        for e in events:
            if e["key"] in counts:
                counts[e["key"]] += 1
            else:
                other += 1
        elapsed = now - c["t_start"]
        self.col_state.set(f"録音中 {elapsed:5.1f}s  打鍵 {len(events)}")
        self.col_level.configure(value=min(1.0, rec.level * 8.0))
        rows = [f"{k}:{counts[k]:3d}" for k in TARGET_KEYS]
        txt = "  ".join(rows[:15]) + "\n" + "  ".join(rows[15:]) + f"\nother:{other}"
        self.col_counts.set(txt)
        self.root.after(100, self._collect_tick)

    def stop_collect(self) -> None:
        c = self.collector
        if c is None:
            return
        self.collector = None
        self.col_start_btn.configure(state="normal")
        self.col_stop_btn.configure(state="disabled")
        self.col_entry.configure(state="disabled")
        self.col_state.set("停止中")
        self.col_level.configure(value=0.0)
        try:
            events = c["keylog"].stop()
        except Exception:
            events = []
        audio, t0 = c["recorder"].stop()
        meta = {
            "keyboard": self.kb_name.get().strip(),
            "mic": c["mic"],
            "mode": c.get("mode", "random"),
            "target_key": c.get("target_key"),
            "hostname": socket.gethostname(),
            "app_version": __version__,
            "lines": c["lines"],
            "typed": c["typed"],
            "line_ok": c["ok"],
            "n_lines": len(c["lines"]),
            "n_keys": len(events),
        }
        if len(audio) < 4410 or not events:
            self._col_log("録音が短すぎるか打鍵がないため、保存しませんでした。")
            try:
                c["session_dir"].rmdir()  # 空のセッションフォルダを残さない
            except OSError:
                pass
            return
        try:
            d = save_session(c["session_dir"], audio, SAMPLE_RATE, t0, events, meta, anchors=getattr(c["recorder"], "anchors", None))
            self._col_log(f"保存しました: {d}（{len(audio) / SAMPLE_RATE:.1f}秒, イベント {len(events)}件）")
            self.status.set(f"セッションを保存: {d.name}")
        except Exception as exc:
            self._col_log(f"保存に失敗: {exc}")
        self.refresh_sessions()

    # ---------- 学習タブ ----------
    def _build_train_tab(self) -> None:
        f = self.tab_train
        top = ttk.Frame(f, padding=8)
        top.pack(fill="x")
        self.train_info = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.train_info, font=_font(10), justify="left").pack(anchor="w")
        row = ttk.Frame(f, padding=(8, 4))
        row.pack(fill="x")
        ttk.Button(row, text="セッション再読込", command=self.refresh_sessions).pack(side="left")
        ttk.Label(row, text="epochs:", font=_font(10)).pack(side="left", padx=(14, 2))
        self.train_epochs = tk.IntVar(value=80)
        ttk.Spinbox(row, from_=10, to=300, width=5, textvariable=self.train_epochs).pack(side="left")
        ttk.Label(row, text="val 割合:", font=_font(10)).pack(side="left", padx=(14, 2))
        self.train_val_frac = tk.DoubleVar(value=0.2)
        ttk.Spinbox(row, from_=0.1, to=0.5, increment=0.05, width=5, textvariable=self.train_val_frac).pack(side="left")
        self.train_btn = ttk.Button(row, text="学習開始", command=self.start_train)
        self.train_btn.pack(side="left", padx=14)
        ttk.Button(row, text="kbd-audio ベースラインと比較", command=self.run_baseline).pack(side="left")

        mrow = ttk.Frame(f, padding=(8, 0))
        mrow.pack(fill="x")
        ttk.Label(mrow, text="学習に使うモード:", font=_font(10)).pack(side="left")
        self.mode_vars: dict[str, tk.BooleanVar] = {}
        for m, label in MODES:
            v = tk.BooleanVar(value=True)
            self.mode_vars[m] = v
            ttk.Checkbutton(mrow, text=label, variable=v).pack(side="left", padx=4)
        self.train_denoise = tk.BooleanVar(value=True)
        ttk.Checkbutton(mrow, text="ノイズ除去（ハイパス100Hz＋スペクトルゲート）", variable=self.train_denoise).pack(side="left", padx=(16, 0))

        srow = ttk.Frame(f, padding=(8, 4))
        srow.pack(fill="x")
        cols = ("name", "mode", "dur", "keys")
        self.sess_tree = ttk.Treeview(srow, columns=cols, show="headings", height=4, selectmode="extended")
        for c, h, w in (("name", "セッション", 170), ("mode", "モード", 130), ("dur", "長さ", 70), ("keys", "対象打鍵", 80)):
            self.sess_tree.heading(c, text=h)
            self.sess_tree.column(c, width=w, anchor="center")
        self.sess_tree.pack(side="left", fill="x", expand=True)
        self._session_rows: dict[str, Path] = {}
        btns = ttk.Frame(srow)
        btns.pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="選択を削除", command=self.delete_selected_sessions).pack(fill="x")
        ttk.Button(btns, text="録音を全削除", command=self.delete_all_sessions).pack(fill="x", pady=2)
        ttk.Button(btns, text="録音とモデルを全削除", command=self.delete_all_data).pack(fill="x")

        self.train_result = tk.StringVar(value="")
        tk.Label(f, textvariable=self.train_result, font=_font(11, True), padx=8, pady=2, fg="#1b5e20").pack(anchor="w")

        frame = ttk.Frame(f, padding=8)
        frame.pack(fill="both", expand=True)
        self.train_log = tk.Text(frame, font=("Consolas", 9), state="disabled")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.train_log.yview)
        self.train_log.configure(yscrollcommand=sb.set)
        self.train_log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _train_log_ui(self, msg: str) -> None:
        self.train_log.configure(state="normal")
        self.train_log.insert("end", f"{msg}\n")
        self.train_log.see("end")
        self.train_log.configure(state="disabled")

    def _selected_session_dirs(self) -> list[Path]:
        """学習に使うモードのチェックが入ったセッションだけを返す。"""
        import json

        allowed = {m for m, v in self.mode_vars.items() if v.get()}
        out = []
        for d in list_sessions():
            try:
                with open(d / "events.json", encoding="utf-8") as fh:
                    meta = json.load(fh).get("meta", {})
            except Exception:
                continue
            mode = meta.get("mode", "random")
            if mode in allowed:
                out.append(d)
        return out

    def refresh_sessions(self) -> None:
        dirs = list_sessions()
        # セッション一覧のツリーを更新
        if hasattr(self, "sess_tree"):
            for iid in self.sess_tree.get_children():
                self.sess_tree.delete(iid)
            self._session_rows = {}
        if not dirs:
            self.train_info.set(f"セッションがまだありません（{SESSIONS_DIR}）。「収集」タブで録音してください。")
            return
        import json

        total_dur = 0.0
        n_events = 0
        per_mode: dict[str, list[int]] = {}
        for d in dirs:
            try:
                with open(d / "events.json", encoding="utf-8") as fh:
                    p = json.load(fh)
                meta = p.get("meta", {})
                dur = float(p.get("duration_s", 0))
                total_dur += dur
                n = sum(1 for e in p.get("events", []) if e.get("key") in TARGET_KEYS)
                n_events += n
                mode = meta.get("mode", "random")
                label = MODE_LABELS.get(mode, mode)
                if mode == "key" and meta.get("target_key"):
                    label = f"特定キー({meta['target_key']})"
                slot = per_mode.setdefault(label, [0, 0])
                slot[0] += 1
                slot[1] += n
                if hasattr(self, "sess_tree"):
                    iid = self.sess_tree.insert("", "end", values=(d.name, label, f"{dur:.0f}s", n))
                    self._session_rows[iid] = d
            except Exception:
                pass
        breakdown = "  ".join(f"{k}: {v[0]}本/{v[1]}打鍵" for k, v in sorted(per_mode.items()))
        names = ", ".join(d.name for d in dirs[-3:])
        more = " ..." if len(dirs) > 3 else ""
        self.train_info.set(
            f"セッション数: {len(dirs)}（合計 {total_dur / 60:.1f}分, 対象キーイベント {n_events}件）\n"
            f"モード別: {breakdown}\n最近: {names}{more}"
        )

    def start_train(self) -> None:
        if self.training:
            return
        dirs = self._selected_session_dirs()
        if not dirs:
            messagebox.showwarning(APP_NAME, "学習対象のセッションがありません。先に「収集」タブで録音するか、モードのチェックを確認してください。")
            return
        self.training = True
        self.train_btn.configure(state="disabled")
        self.train_result.set("")
        try:
            epochs = int(self.train_epochs.get() or 80)
        except Exception:
            epochs = 80
        try:
            val_frac = float(self.train_val_frac.get() or 0.2)
        except Exception:
            val_frac = 0.2
        epochs = max(1, min(1000, epochs))
        val_frac = max(0.05, min(0.5, val_frac))
        kb = self.kb_name.get().strip()

        def progress(msg: str) -> None:
            self.q.put(("train_log", msg))

        def worker() -> None:
            try:
                from .train import train_model

                res = train_model(session_dirs=dirs, epochs=epochs, val_fraction=val_frac, keyboard=kb, denoise=bool(self.train_denoise.get()), progress=progress)
                self.q.put(("train_done", res))
            except Exception as exc:
                import traceback

                self.q.put(("train_log", "学習に失敗: " + str(exc)))
                self.q.put(("train_log", traceback.format_exc()))
                self.q.put(("train_done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _train_done_ui(self, res: dict | None) -> None:
        self.training = False
        self.train_btn.configure(state="normal")
        if res is None:
            self.train_result.set("学習失敗（ログを確認）")
            return
        self.train_result.set(
            f"学習完了: val_acc={res['val_acc'] * 100:.1f}% (epoch {res['best_epoch']}, train={res['n_train']}, val={res['n_val']}) → {Path(res['model_path']).name}"
        )
        self.status.set("モデルを保存しました")
        self.refresh_models()

    # ---------- 削除 ----------
    def delete_selected_sessions(self) -> None:
        sel = list(self.sess_tree.selection())
        if not sel:
            messagebox.showinfo(APP_NAME, "削除するセッションを一覧から選んでください。")
            return
        names = [self._session_rows[i].name for i in sel if i in self._session_rows]
        if not names:
            return
        if not messagebox.askyesno(APP_NAME, f"{len(names)}件の録音を削除します。よろしいですか？\n" + "\n".join(names[:8]) + ("..." if len(names) > 8 else "")):
            return
        import shutil

        for i in sel:
            d = self._session_rows.get(i)
            if d is not None:
                shutil.rmtree(d, ignore_errors=True)
        self.refresh_sessions()
        self.status.set(f"{len(names)}件の録音を削除しました")

    def delete_all_sessions(self) -> None:
        import shutil

        dirs = list_sessions()
        if not dirs:
            messagebox.showinfo(APP_NAME, "削除する録音はありません。")
            return
        if not messagebox.askyesno(APP_NAME, f"録音（セッション）をすべて削除します（{len(dirs)}件）。よろしいですか？\n※ 元に戻せません"):
            return
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        self.refresh_sessions()
        self.status.set("すべての録音を削除しました")

    def delete_selected_model(self) -> None:
        name = self.pre_model.get()
        if not name or not (MODELS_DIR / name).exists():
            messagebox.showinfo(APP_NAME, "削除するモデルを選んでください。")
            return
        if not messagebox.askyesno(APP_NAME, f"モデル '{name}' を削除します。よろしいですか？"):
            return
        try:
            (MODELS_DIR / name).unlink()
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        self.refresh_models()
        self.status.set(f"モデルを削除: {name}")

    def delete_all_models(self) -> None:
        files = sorted(MODELS_DIR.glob("*.pt"))
        if not files:
            messagebox.showinfo(APP_NAME, "削除するモデルはありません。")
            return
        if not messagebox.askyesno(APP_NAME, f"すべてのモデル（{len(files)}件）を削除します。よろしいですか？\n※ 元に戻せません"):
            return
        for f in files:
            try:
                f.unlink()
            except Exception:
                pass
        self.refresh_models()
        self.status.set("すべてのモデルを削除しました")

    def delete_all_data(self) -> None:
        import shutil

        dirs = list_sessions()
        files = sorted(MODELS_DIR.glob("*.pt"))
        if not dirs and not files:
            messagebox.showinfo(APP_NAME, "削除する録音・モデルはありません。")
            return
        if not messagebox.askyesno(
            APP_NAME,
            f"すべての録音（{len(dirs)}件）とすべてのモデル（{len(files)}件）を削除します。よろしいですか？\n※ 元に戻せません",
        ):
            return
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        for f in files:
            try:
                f.unlink()
            except Exception:
                pass
        self.refresh_sessions()
        self.refresh_models()
        self.status.set("すべての録音とモデルを削除しました")

    def run_baseline(self) -> None:
        if self.training:
            return

        def worker() -> None:
            try:
                from .baseline import evaluate_template_baseline

                dirs = self._selected_session_dirs()
                res = evaluate_template_baseline(session_dirs=dirs, progress=lambda m: self.q.put(("train_log", m)))
                self.q.put(("train_log", f"[baseline] kbd-audio keytap 方式（平均波形テンプレートの相関）: val_acc={res['acc'] * 100:.1f}%  (n_val={res['n_val']})"))
            except Exception as exc:
                self.q.put(("train_log", f"[baseline] 失敗: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    # ---------- 推論タブ ----------
    def _build_predict_tab(self) -> None:
        f = self.tab_predict
        top = ttk.Frame(f, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="マイク:", font=_font(10)).grid(row=0, column=0, sticky="w")
        self.pre_mic = ttk.Combobox(top, width=46, state="readonly")
        self.pre_mic.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Button(top, text="更新", command=self.refresh_devices).grid(row=0, column=2, padx=2)
        ttk.Label(top, text="モデル:", font=_font(10)).grid(row=0, column=3, sticky="w", padx=(12, 0))
        self.pre_model = ttk.Combobox(top, width=38, state="readonly")
        self.pre_model.grid(row=0, column=4, sticky="w", padx=4)
        ttk.Button(top, text="再読込", command=self.refresh_models).grid(row=0, column=5, padx=2)
        ttk.Button(top, text="モデル削除", command=self.delete_selected_model).grid(row=0, column=6, padx=(8, 0))
        ttk.Button(top, text="全モデル削除", command=self.delete_all_models).grid(row=0, column=7, padx=2)

        row2 = ttk.Frame(f, padding=(8, 0, 8, 4))
        row2.pack(fill="x")
        self.pre_start_btn = ttk.Button(row2, text="推論開始", command=self.start_predict)
        self.pre_start_btn.pack(side="left")
        self.pre_stop_btn = ttk.Button(row2, text="停止", command=self.stop_predict, state="disabled")
        self.pre_stop_btn.pack(side="left", padx=6)
        ttk.Button(row2, text="クリア", command=self.clear_predict).pack(side="left")
        ttk.Button(row2, text="ファイルから推測...", command=self.predict_from_file).pack(side="left", padx=10)
        ttk.Label(row2, text="しきい値:", font=_font(10)).pack(side="left", padx=(14, 2))
        self.pre_thresh = tk.DoubleVar(value=0.50)
        ttk.Scale(row2, from_=0.2, to=0.95, variable=self.pre_thresh, length=130, command=lambda _v: self.pre_thresh_lbl.set(f"{self.pre_thresh.get():.2f}")).pack(side="left")
        self.pre_thresh_lbl = tk.StringVar(value="0.50")
        ttk.Label(row2, textvariable=self.pre_thresh_lbl, font=_font(10)).pack(side="left", padx=4)
        self.pre_hide_unknown = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="? はテキストに出さない", variable=self.pre_hide_unknown).pack(side="left", padx=6)
        self.pre_level = ttk.Progressbar(row2, length=120, maximum=1.0)
        self.pre_level.pack(side="right")
        ttk.Label(row2, text="音量", font=_font(9)).pack(side="right", padx=4)

        self.pre_state = tk.StringVar(value="停止中")
        ttk.Label(f, textvariable=self.pre_state, font=_font(10, True), padding=(8, 0)).pack(anchor="w")

        outbox = ttk.LabelFrame(f, text=" 推測されたテキスト ", padding=6)
        outbox.pack(fill="x", padx=8, pady=6)
        self.pre_text = tk.Text(outbox, height=6, font=("Consolas", 15), wrap="char")
        self.pre_text.pack(fill="x")

        hist = ttk.LabelFrame(f, text=" 最近の打鍵と予測 ", padding=6)
        hist.pack(fill="both", expand=True, padx=8, pady=6)
        cols = ("time", "pred", "conf", "second", "second_conf", "strength")
        self.pre_tree = ttk.Treeview(hist, columns=cols, show="headings", height=10)
        heads = {"time": "時刻(s)", "pred": "推定キー", "conf": "確率", "second": "次点", "second_conf": "次点確率", "strength": "オンセット強度"}
        for c in cols:
            self.pre_tree.heading(c, text=heads[c])
            self.pre_tree.column(c, width=110 if c != "pred" else 90, anchor="center")
        self.pre_tree.pack(fill="both", expand=True)

    def refresh_models(self) -> None:
        files = sorted(MODELS_DIR.glob("*.pt")) if MODELS_DIR.exists() else []
        names = [p.name for p in files]
        cur = self.pre_model.get()
        self.pre_model["values"] = names
        if names:
            if cur in names:
                self.pre_model.current(names.index(cur))
            else:
                self.pre_model.current(len(names) - 1)

    def _predict_event_ui(self, ev: dict) -> None:
        ch = display_char(ev["char"])
        if ev["char"] == "backspace":
            # 推測されたテキストでも直前の1文字を消す
            content = self.pre_text.get("1.0", "end-1c")
            if content:
                self.pre_text.delete("end-2c", "end-1c")
        elif ev["char"] == "?":
            # 確信度がしきい値未満の打鍵（表には残すが、テキストには既定で出さない）
            if not self.pre_hide_unknown.get():
                self.pre_text.insert("end", "?")
                self.pre_text.see("end")
        elif ch not in ("·",):
            self.pre_text.insert("end", ch)
            self.pre_text.see("end")
        top = ev.get("top") or []
        second = top[1] if len(top) > 1 else ("", 0.0)
        self.pre_tree.insert(
            "",
            0,
            values=(
                f"{ev['time']:.2f}",
                display_char(ev["pred"]),
                f"{ev['conf'] * 100:.1f}%",
                display_char(second[0]),
                f"{second[1] * 100:.1f}%",
                f"{ev.get('strength', 0.0):.1f}",
            ),
        )
        kids = self.pre_tree.get_children()
        for k in kids[40:]:
            self.pre_tree.delete(k)

    def clear_predict(self) -> None:
        self.pre_text.delete("1.0", "end")
        for k in self.pre_tree.get_children():
            self.pre_tree.delete(k)

    def start_predict(self) -> None:
        if self.live is not None:
            return
        name = self.pre_model.get()
        if not name or not (MODELS_DIR / name).exists():
            messagebox.showwarning(APP_NAME, "モデルがありません。「学習」タブで学習してください。")
            return
        try:
            self.predictor = Predictor(MODELS_DIR / name, threshold=float(self.pre_thresh.get()))
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"モデルを読み込めません: {exc}")
            return
        self.predictor.threshold = float(self.pre_thresh.get())
        dev = self._selected_device(self.pre_mic)
        self.live = LivePredictor(
            self.predictor,
            device=dev,
            on_event=lambda ev: self.q.put(("predict_event", ev)),
            on_error=lambda exc: self.q.put(("info", f"推論エラー: {exc}")),
        )
        try:
            self.live.start()
        except Exception as exc:
            self.live = None
            messagebox.showerror(APP_NAME, f"マイクを開けません: {exc}")
            return
        self.pre_start_btn.configure(state="disabled")
        self.pre_stop_btn.configure(state="normal")
        self.pre_state.set(f"推論中（モデル: {name} / キーボード: {self.predictor.keyboard} / しきい値 {self.predictor.threshold:.2f}）")
        self._predict_tick()

    def _predict_tick(self) -> None:
        if self.live is None:
            return
        self.predictor.threshold = float(self.pre_thresh.get())
        self.pre_level.configure(value=min(1.0, self.live.level * 8.0))
        self.root.after(100, self._predict_tick)

    def stop_predict(self) -> None:
        if self.live is None:
            return
        self.live.stop()
        self.live = None
        self.pre_start_btn.configure(state="normal")
        self.pre_stop_btn.configure(state="disabled")
        self.pre_level.configure(value=0.0)
        self.pre_state.set("停止中")

    def predict_from_file(self) -> None:
        from .audio import AUDIO_EXTS

        patterns = " ".join(f"*{e}" for e in AUDIO_EXTS)
        path = filedialog.askopenfilename(
            title="音声ファイルを選択（wav / mp3 / flac / ogg / m4a / kbd など）",
            initialdir=str(SESSIONS_DIR),
            filetypes=[("音声ファイル", patterns), ("すべて", "*.*")],
        )
        if not path:
            return
        if getattr(self, "_file_busy", False):
            messagebox.showinfo(APP_NAME, "前のファイルを推測中です。完了までお待ちください。")
            return
        name = self.pre_model.get()
        if not name or not (MODELS_DIR / name).exists():
            messagebox.showwarning(APP_NAME, "モデルがありません。「学習」タブで学習してください。")
            return
        try:
            pred = Predictor(MODELS_DIR / name, threshold=float(self.pre_thresh.get()))
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"モデルを読み込めません: {exc}")
            return
        self._file_busy = True
        self.pre_state.set(f"ファイルを推測中... {Path(path).name}")
        self.status.set(f"ファイルを推測中... {Path(path).name}")

        def worker() -> None:
            try:
                text, events = pred.predict_file(path)
                self.q.put(("file_done", (path, text, events)))
            except Exception as exc:  # UI スレッドを止めない
                self.q.put(("file_error", (path, str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def _file_done_ui(self, payload) -> None:
        path, text, events = payload
        self._file_busy = False
        self.clear_predict()
        # テキストは _predict_event_ui がイベント列から組み立てる（二重表示を避ける）
        for ev in events:
            self._predict_event_ui(ev)
        self.pre_state.set(f"ファイル推測完了: {Path(path).name}（{len(events)}打鍵）")
        self.status.set(f"ファイル推測完了: {Path(path).name}（{len(events)}打鍵）")

    def _file_error_ui(self, payload) -> None:
        path, msg = payload
        self._file_busy = False
        self.pre_state.set("停止中")
        self.status.set("ファイル推測に失敗")
        messagebox.showerror(APP_NAME, f"推測に失敗: {Path(path).name}\n{msg}")

    # ---------- 情報タブ ----------
    def _build_info_tab(self) -> None:
        f = self.tab_info
        txt = tk.Text(f, font=_font(10), wrap="word", padx=10, pady=10)
        txt.pack(fill="both", expand=True)
        from .kbd_audio import available_tools

        tools = available_tools()
        tool_lines = "\n".join(f"  - {k}: {v}" for k, v in tools.items()) or "  （未ビルド: scripts/build_kbd_audio.sh を実行）"
        body = f"""{APP_NAME} {__version__}

目的: マイクで拾った打鍵音から、押されたキー（a-z, 0-9, スペース, Enter, Backspace）を学習して推測します。
      kbd-audio (https://github.com/ggerganov/kbd-audio) の録音形式 (.kbd) とツールを利用しています。

操作手順:
  1. 「収集」タブでマイクとキーボード名を選び、「収集開始」→ 画面の文字列をそのまま入力（Enterで次行）
  2. 何セッションか録音したら「学習」タブで「学習開始」
  3. 「推論」タブでマイクを選び「推論開始」→ 打鍵すると推定結果が表示されます
   ・「?」は「打鍵は検出したが、確信度がしきい値未満」の意味。既定ではテキストに出さず、表にだけ残します
   ・無入力時のノイズは音量ゲート（局所中央値+9dB かつ -55dBFS 以上）で弾くので、無音で ? は出ません

ノイズ除去:
  学習・推論のどちらでも、音声に「100Hz ハイパス＋スペクトルゲート」の簡易ノイズ除去を適用します
  （学習タブのチェックで ON/OFF 可能。モデルに設定が記録され、推論時はその設定に従います）。

削除:
  学習タブ: セッションを選んで削除 / 録音を全削除 / 録音とモデルを全削除
  推論タブ: 選択中のモデルを削除 / 全モデルを削除

データの保存先:
  {SESSIONS_DIR}
モデルの保存先:
  {MODELS_DIR}

kbd-audio ツール:
{tool_lines}

注意:
  自分が所有するPC・キーボードでの実験用です。他人の端末での録音・解析は法律違反になり得ます。
  録音にはパスワードなど機密情報を入力しないでください。
"""
        txt.insert("1.0", body)
        txt.configure(state="disabled")


def main() -> None:
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.lift()
    root.attributes("-topmost", True)
    root.after(800, lambda: root.attributes("-topmost", False))
    root.focus_force()
    root.mainloop()


if __name__ == "__main__":
    main()
