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


MODES = [("words", "単語"), ("sentences", "文章"), ("digits", "数字"), ("allkeys", "全キー"), ("key", "特定キー"), ("random", "ランダム文字")]
MODE_LABELS = dict(MODES)

# 打ちやすい短い英単語（小文字のみ）
WORDS = (
    "the and for are but not you all any can had her was one our out day get has him his how man new now old see two way who boy did its let put say she too use "
    "dad mom cat dog sun run big red box top cup pen map hat bed bag bus car fly ice job key leg mud net oak pie rat sit toy van wax zip "
    "ask act add age air arm art bad bar bat bay bee bit bow bug buy cap cow cry cut dry ear eat egg end eye fan far fat few fix fog fun gas "
    "gap gem got gum guy gym ham hen hit hop hot hut jam jar jet joy kid kit lap law lay lid lip log low mad may men mix mop nap nod nut off oil "
    "own pad pan paw pay pet pig pin pop pot rag ram raw rid rob rod row rub rug sad saw sea set sew shy sip sir six sky sob son sum tab tag tan tap "
    "tar tax tea ten tie tin tip toe ton try tub tug van vet vow wag war wet win wig win yet zoo "
    "about above after again alone along also always among apple around away baby back bake ball band bank base bath bean bear beat bell belt best bike "
    "bird blue boat body book boot born both bowl cake call came camp card care cart case cash cast cent city clay clip club coat code cold come cook cool "
    "corn cost cozy cube cute dark date dawn deal dear deep desk dish door down draw drop drum dust each east easy edge else even ever face fact fair fall "
    "farm fast feel feet fill film find fine fire fish five flag flat flow food foot fork form four free from full game gate gift girl give glad glow "
    "gold good gray grow hand hang hard have head hear heat help here hero hide high hill hold hole home hope horn hour huge hunt hurt idea inch into iron "
    "item join jump just keep kind king kite knee know lace lake lamp land last late leaf lean left life lift like line link lion list live load lock long "
    "look loop lose loud love luck made mail main make many mark mask mass math meal mean meat meet melt menu mile milk mind mine mint miss mode moon more "
    "most move much music must name near neck need nest next nice nine node none noon note nose open oven over pack page pain pair palm park part pass past "
    "path peak pear pick pile pine pink pipe plan play plot poem pond pool port post pull pure push race rain read real rest rice rich ride ring rise road "
    "rock role roll roof room root rope rose rule rush safe sail salt same sand save seat seed seem self send ship shoe shop shot show side sign silk sing "
    "sink size skin slip slow snap snow soap soft soil some song soon sort soup spin spot star stay step stop such suit sure swim tail take talk tall "
    "tank tape task team tell tent term test text than that them then they thin this time tiny told tone took tool tour town tree trim trip true turn "
    "type unit upon used user very view vote wait wake walk wall want warm wash wave weak wear week well went were west what when wide wife wild will wind "
    "wine wing wire wish with wood wool word work worm wrap yard yarn year your zero zone"
).split()

# 打ちやすい短い英文（小文字・記号なし）
SENTENCES = [
    "the sun is up and the sky is blue",
    "we can walk to the park and play",
    "my cat likes to sit on the warm mat",
    "she has a red bag and a blue hat",
    "lets go home and eat some hot soup",
    "the old man can fix any kind of car",
    "i will read one book and then go to bed",
    "he put the key on the top of the box",
    "we saw a big bird fly over the lake",
    "can you pass me the pen and the pad",
    "the dog ran to the door and sat down",
    "it was a cold day so we kept the fire on",
    "they went to the new shop to buy a toy",
    "she cut the cake and gave us each a piece",
    "look at the map and tell me the way",
    "the boy got a kite and flew it all day",
    "we like to swim in the cool blue sea",
    "he has a job at the farm near the hill",
    "the fish swam by the rock and the reed",
    "mom gave me a cup of tea and a bun",
    "the rain did stop and the sun came out",
    "i can see the moon and a few stars",
    "the kids ran up the hill to the big oak",
    "my dad will take us to the zoo on sunday",
    "she sat by the fire and read a good book",
    "the box was full of old toys and games",
    "we got on the bus and went to town",
    "the pig ate the corn and lay in the mud",
    "he can play the drum and the old horn",
    "i want to see the new film at the show",
    "the van was in the mud at the end of the lane",
    "a fox ran out of the fog and into the wood",
    "she has a kind heart and a warm smile",
    "we need to get a new lamp for the desk",
    "the tea is hot so let it cool for a bit",
    "he took the last seat on the bus to town",
    "the cat slept on the soft rug by the fire",
    "i like to read and write in my own way",
    "the sun set and the sky went pink and gold",
    "we sang a song and danced in the rain",
]


def generate_random_lines(n_lines: int = 8, seed: int | None = None) -> list[str]:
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


def generate_words_lines(n_lines: int = 8, seed: int | None = None) -> list[str]:
    """英単語を並べた行。"""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        target_len = rng.randint(28, 40)
        ws: list[str] = []
        length = 0
        while length < target_len:
            w = rng.choice(WORDS)
            ws.append(w)
            length += len(w) + 1
        lines.append(" ".join(ws))
    return lines


def generate_sentence_lines(n_lines: int = 8, seed: int | None = None) -> list[str]:
    """短い英文を並べた行。"""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        s = rng.choice(SENTENCES)
        while len(s) < 24:
            s += " " + rng.choice(SENTENCES)
        lines.append(s)
    return lines


def generate_digits_lines(n_lines: int = 8, seed: int | None = None) -> list[str]:
    """数字とスペースの行（例: 482 9137 06 7351 ...）。"""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        target_len = rng.randint(26, 38)
        groups: list[str] = []
        length = 0
        while length < target_len:
            gl = rng.choice([1, 2, 3, 3, 4, 5])
            groups.append("".join(rng.choice("0123456789") for _ in range(gl)))
            length += gl + 1
        lines.append(" ".join(groups))
    return lines


def generate_allkeys_lines(n_lines: int = 8, reps: int = 5, seed: int | None = None) -> list[str]:
    """全キー（a-z, 0-9）を 1 キーずつ reps 回連続で打つ行（各キーを満遍なく集める）。

    例: `qqqqq zzzzz mmmmm ...`（グループ間のスペースと行末の Enter も同時に集まる）
    """
    rng = random.Random(seed)
    keys = list("abcdefghijklmnopqrstuvwxyz0123456789")
    lines: list[str] = []
    cur = ""
    while len(lines) < n_lines:
        rng.shuffle(keys)
        for k in keys:
            g = k * max(1, int(reps))
            if not cur:
                cur = g
            elif len(cur) + 1 + len(g) <= 34:
                cur += " " + g
            else:
                lines.append(cur)
                cur = g
                if len(lines) >= n_lines:
                    break
    if cur and len(lines) < n_lines:
        lines.append(cur)
    return lines[:n_lines]


def generate_key_lines(n_lines: int = 8, key: str = "a", seed: int | None = None) -> list[str]:
    """特定のキーを繰り返し押す行（繰り返し + 前後との組み合わせ）。"""
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    alnum = letters + "0123456789"
    if key == "space":
        # 1文字ずつスペースで区切って打つ行
        lines = []
        for _ in range(n_lines):
            chars = [rng.choice(letters) for _ in range(14)]
            lines.append(" ".join(chars))
        return lines
    if key == "enter":
        # 短い行を多く（行ごとに Enter）
        return [" ".join(rng.choice(WORDS) for _ in range(3)) for _ in range(max(n_lines, 20))]
    if key == "backspace":
        # 短い行を打ってから Backspace で消す（1行 = 10〜18文字）
        lines = []
        for _ in range(n_lines):
            ws: list[str] = []
            length = 0
            while length < rng.randint(10, 18):
                w = rng.choice(WORDS)
                if len(w) > 7:
                    continue
                ws.append(w)
                length += len(w) + 1
            lines.append(" ".join(ws))
        return lines
    if key not in alnum:
        key = "a"
    others_all = [c for c in alnum if c != key]
    lines = []
    for _ in range(n_lines):
        parts = [key * 4, key * 4]
        others = rng.sample(others_all, 10)
        parts += [c + key for c in others[:5]]
        parts += [key + c for c in others[5:]]
        parts += [key * 6]
        lines.append(" ".join(parts))
    return lines


def generate_lines(n_lines: int = 8, seed: int | None = None, mode: str = "random", key: str | None = None) -> list[str]:
    """モードに応じて入力対象の行を生成する。"""
    if mode == "words":
        return generate_words_lines(n_lines, seed)
    if mode == "sentences":
        return generate_sentence_lines(n_lines, seed)
    if mode == "digits":
        return generate_digits_lines(n_lines, seed)
    if mode == "allkeys":
        return generate_allkeys_lines(n_lines, seed=seed)
    if mode == "key":
        return generate_key_lines(n_lines, key or "a", seed)
    return generate_random_lines(n_lines, seed)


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
    anchors: list | None = None,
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
                "repeat": bool(e.get("repeat", False)),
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
        "clock_anchors": anchors or [],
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
        "anchors": meta.get("clock_anchors") or None,
        "meta": meta.get("meta", {}),
        "payload": meta,
    }
