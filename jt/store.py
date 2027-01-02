"""記録の読み書き。途中で止まっても前の記録が残るようにし、1 つの資料フォルダを 2 つの窓で同時に開かせない。"""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import time
from pathlib import Path

CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")      # SVG（XML）に入れられない文字


class Stale(ValueError):
    """ほかの窓で、先に変わっていた。"""


def again(f):
    """ほかのソフト（ウイルス対策・同期など）がつかんでいる間は、少し待ってやり直す。"""
    for wait in (.05, .1, .2, .4, .8, None):
        try: return f()
        except PermissionError:
            if wait is None: raise ValueError("保存できませんでした。ほかのソフトが資料のファイルを使っているか、書き込めない場所です。少し待ってから、もう一度操作してください")
            time.sleep(wait)


def write(p, v, **how):
    """別の名前で書き終えてから置き換える。置き換える前のものは、1 つだけ .bak に残す。"""
    t = p.with_name(p.name + ".tmp")
    def put():
        with open(t, "w", encoding="utf-8", newline="\n") as f: json.dump(v, f, ensure_ascii=False, **how); f.flush(); os.fsync(f.fileno())
    again(put)
    if p.exists() and whole(p) is not None: again(lambda: shutil.copyfile(p, p.with_name(p.name + ".bak")))
    again(lambda: t.replace(p))


def whole(p):
    try: v = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError): return None
    return v if isinstance(v, dict) else None


def read(p, empty=None):
    """壊れていたら、1 つ前の記録を読む。"""
    bak = p.with_name(p.name + ".bak")
    if not p.exists() and not bak.exists() and empty is not None: return empty
    v = whole(p)
    if v is None: v = whole(bak)
    if v is None: raise ValueError("「%s」の記録が壊れていて、開けません。資料のフォルダの log.jsonl に、操作の記録が残っています" % p.parent.name)
    return v


def broken(case): return any((case / n).exists() and whole(case / n) is None for n in ("case.json", "state.json")) or (not (case / "state.json").exists() and (case / "state.json.bak").exists())


def rev(case):
    """資料の新しさの印。記録は追記だけなので、大きさが変われば、何かが保存されている。"""
    f = case / "log.jsonl"; return f.stat().st_size if f.exists() else 0


def clean(v):
    """画面から届いた文字から、ファイルを壊す文字を除く。"""
    if isinstance(v, str): return v if len(v) > 100_000 else CONTROL.sub("", v)
    if isinstance(v, list): return [clean(q) for q in v] if v and isinstance(v[0], (str, dict, list)) else v
    return {k: clean(q) for k, q in v.items()} if isinstance(v, dict) else v


def hold(root):
    """資料フォルダを、この窓だけで使う。使われていれば None。閉じれば（途中で落ちても）外れる。"""
    f = open(Path(root) / ".lock", "a+b")
    try:
        if os.name == "nt": import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK): f.close(); return None      # そのほかは、鍵をかけられない置き場なので、そのまま使う
    return f
