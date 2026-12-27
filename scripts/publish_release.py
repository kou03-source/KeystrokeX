"""学習済みモデルを GitHub Releases にアップロードする。

使い方（Git Bash）:
    export GITHUB_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill | grep '^password=' | cut -d= -f2-)
    .venv/Scripts/python scripts/publish_release.py --tag model-builtin-keyboard-v1

モデル名は metadata の keyboard から作り、ASCII 安全なファイル名に変換してアップロードする。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"
REPO = "kou03-source/KeystrokeX"


def api(method: str, url: str, data: bytes | None = None, headers: dict | None = None):
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok:
        raise SystemExit("GITHUB_TOKEN が未設定です")
    h = {"Authorization": f"token {tok}", "Accept": "application/vnd.github+json", "User-Agent": "keystrokex-release"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    with urllib.request.urlopen(req) as resp:
        body = resp.read()
        return resp.status, json.loads(body or b"{}")


def _session_count(v) -> str:
    if isinstance(v, (list, tuple)):
        return str(len(v))
    if isinstance(v, int):
        return str(v)
    return str(v).split()[0] if str(v).strip() else "0"


def ascii_asset_name(model_path: Path, keyboard: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", keyboard).strip("-")
    return f"KeystrokeX_{slug}{model_path.suffix}" if slug else f"KeystrokeX_model{model_path.suffix}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="model-builtin-keyboard-v1")
    ap.add_argument("--model", default=None, help="models/*.pt（省略時は最新）")
    args = ap.parse_args()

    model = Path(args.model) if args.model else max((ROOT / "models").glob("*.pt"), key=lambda p: p.stat().st_mtime)
    import torch

    ck = torch.load(str(model), map_location="cpu", weights_only=False)
    md = ck.get("metadata", {})
    keyboard = md.get("keyboard", model.stem)
    classes = md.get("classes", [])
    val_acc = float(md.get("val_acc", 0.0))
    asset_name = ascii_asset_name(model, keyboard)
    print("model:", model.name, "-> asset:", asset_name)

    notes = (
        f"## Pretrained model — {keyboard}\n\n"
        f"A KeyNet model trained on keystroke sounds recorded on this machine's built-in keyboard with its built-in microphone.\n\n"
        f"- **Keys**: {', '.join(classes)} ({len(classes)} classes)\n"
        f"- **Training data**: {_session_count(md.get('train_sessions', []))} train sessions + {_session_count(md.get('val_sessions', []))} validation sessions "
        f"({md.get('n_train')} train / {md.get('n_val')} val keystrokes)\n"
        f"- **Noise reduction**: {'on' if md.get('denoise', True) else 'off'} (100 Hz high-pass + spectral gate)\n"
        f"- **Validation accuracy** (held-out sessions): **{val_acc * 100:.1f}%**\n"
        f"- **Created**: {md.get('created_at', '')}\n\n"
        "### Usage\n"
        f"1. Download `{asset_name}` below\n"
        "2. Put it in the `models/` folder of KeystrokeX\n"
        "3. In the Predict tab, pick the model and click Start (or use *Predict from file...*)\n\n"
        "> This model only matches the keyboard and microphone position it was trained on. Accuracy on other keyboards/mics will be poor.\n\n"
        "---\n\n"
        f"## 学習済みモデル — {keyboard}\n\n"
        "この PC の内蔵キーボードと内蔵マイクで収録した打鍵音で学習した KeyNet モデルです。\n\n"
        f"- **対象キー**: {', '.join(classes)}（{len(classes)} クラス）\n"
        f"- **学習データ**: train {_session_count(md.get('train_sessions', []))} セッション + val {_session_count(md.get('val_sessions', []))} セッション（{md.get('n_train')} / {md.get('n_val')} 打鍵）\n"
        f"- **ノイズ除去**: {'有効' if md.get('denoise', True) else '無効'}（100Hz ハイパス + スペクトルゲート）\n"
        f"- **検証精度**（別セッション）: **{val_acc * 100:.1f}%**\n"
        f"- **作成日**: {md.get('created_at', '')}\n\n"
        "### 使い方\n"
        f"1. 下の `{asset_name}` をダウンロード\n"
        "2. KeystrokeX の `models/` フォルダに入れる\n"
        "3. 「推論」タブでモデルを選んで「推論開始」（または「ファイルから推測...」）\n\n"
        "※ このモデルは学習したキーボード・マイク位置専用です。別のキーボードでは精度が出ません。\n"
    )
    payload = {"tag_name": args.tag, "name": f"KeystrokeX pretrained model — {keyboard}", "body": notes, "draft": False, "prerelease": False}
    try:
        _st, rel = api("POST", f"{API}/repos/{REPO}/releases", json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
    except urllib.error.HTTPError as e:
        if e.code == 422:  # 既存リリースを更新
            _st, rel = api("GET", f"{API}/repos/{REPO}/releases/tags/{args.tag}")
            _st, rel = api("PATCH", f"{API}/repos/{REPO}/releases/{rel['id']}", json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
        else:
            raise
    print("release:", rel["html_url"])

    # 既存アセットのうち同名・名前化けした旧アセットを削除
    _st, assets = api("GET", f"{API}/repos/{REPO}/releases/{rel['id']}/assets")
    for a in assets:
        if a["name"] == asset_name or a["name"].endswith(model.suffix):
            api("DELETE", f"{API}/repos/{REPO}/releases/assets/{a['id']}")
            print("deleted old asset:", a["name"])
    up = rel["upload_url"].split("{")[0]
    _st, asset = api("POST", f"{up}?name={urllib.parse.quote(asset_name)}", model.read_bytes(), {"Content-Type": "application/octet-stream"})
    print("uploaded:", asset["name"], asset["size"], "bytes")
    print("download:", asset["browser_download_url"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
