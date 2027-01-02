"""実測図の画像の資料。原図は source/ に写すだけで、書き換えない。

線は「画像の画素の位置」で持ち、合わせ（中軸線・縮尺・左右反転）の版を通して図の mm に直す。合わせ直しても線は原図に付いてくる。
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np

from . import store

MAX_SIDE = 8000            # 画面用の画像の長い辺 [画素]
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def create(root: Path, name: str, origin: str, filename: str, data: str) -> str:
    from PIL import Image, ImageOps
    name = name.strip(); ext = Path(filename).suffix.lower()
    if not name or len(name) > 60 or re.search(r'[\\/:*?"<>|\x00-\x1f]', name) or name.strip(". ") != name: raise ValueError('資料名に使えない文字があります（\\ / : * ? " < > | や、始めと終わりの点は使えません）')
    if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name.lower()) or name.startswith(".") or name.lower().endswith((".json", ".tmp", ".bak")): raise ValueError("その資料名は使えません。別の名前にしてください")
    if not origin.strip(): raise ValueError("出典を入れてください（自作の図なら、作成者と年）")
    if ext not in EXTS: raise ValueError("PNG・JPEG・TIFF・BMP の画像を選んでください（PDF は画像に直してから）")
    if any(q.name.lower() == name.lower() for q in root.iterdir()): raise ValueError("同じ名前の資料があります。別の名前にしてください")
    raw = base64.b64decode(data, validate=True); Image.MAX_IMAGE_PIXELS = 400_000_000
    try: im = Image.open(io.BytesIO(raw)); im.load()
    except Exception: raise ValueError("画像として読めませんでした")
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I") or im.mode == "F":
        a = np.asarray(im, float); lo, hi = np.percentile(a, (.5, 99.5)); im = Image.fromarray(np.clip((a - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype("u1"))
    elif im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, "white"); im = Image.alpha_composite(bg, im).convert("RGB")
    elif im.mode not in ("L", "RGB"): im = im.convert("L" if im.mode == "1" else "RGB")
    full = im.size; im.thumbnail((MAX_SIDE, MAX_SIDE)); w, h = im.size
    import shutil; last, case = root / name, root / f".作りかけ_{name}"; shutil.rmtree(case, ignore_errors=True); (case / "source").mkdir(parents=True); (case / "source" / ("原図" + ext)).write_bytes(raw); im.save(case / "source" / "画面用.png")
    s = 200 / max(w, h)     # 合わせる前の仮の大きさ
    c = dict(type="trace", name=name, origin=origin.strip()[:300], source="原図" + ext, source_name=Path(filename).name, source_sha256=hashlib.sha256(raw).hexdigest(), full_size=full, size=[w, h], scale=4, fill="black", current="c000",
             axes={"c000": dict(provisional=True, B=[w / 2, h], up=[0.0, -1.0], right=[1.0, 0.0], s=s, top=h * s, time=time.strftime("%Y-%m-%d %H:%M:%S"))})
    (case / "case.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"); store.again(lambda: case.rename(last)); return name


def to_px(A, P):
    P = np.asarray(P, float) / A["s"]; return np.array(A["B"]) + P[..., :1] * np.array(A["right"]) + P[..., 1:] * np.array(A["up"])


def to_mm(A, Q):
    q = np.asarray(Q, float) - A["B"]; return np.stack([q @ np.array(A["right"]), q @ np.array(A["up"])], -1) * A["s"]


def calibrate(c, pts, cm: float, flip: bool) -> str:
    """pts＝今の図の座標で押した 4 点：中軸線の上・下（下は器のいちばん低い高さ）、スケールの両端。cm＝その間の長さ。"""
    Q = to_px(c["axes"][c["current"]], np.asarray(pts, float))
    if Q.shape != (4, 2) or not np.isfinite(Q).all(): raise ValueError("4 つの点を順に押してください")
    if not 0 < cm <= 200: raise ValueError("スケールの長さを cm で入れてください")
    T, B, a, b = Q; h, bar = np.linalg.norm(T - B), np.linalg.norm(b - a)
    if h < 20 or bar < 20: raise ValueError("点が近すぎます。離れた 2 点を押してください")
    up = (T - B) / h; right = np.array([-up[1], up[0]]); v = (b - a) / bar
    if up[1] > 0: raise ValueError("中軸線は、上の端を先に押してください")
    A = dict(B=B.tolist(), up=up.tolist(), right=(-right if flip else right).tolist(), s=cm * 10 / bar, flip=bool(flip), cm=cm, px=Q.round(3).tolist(), top=float(h * cm * 10 / bar),
             bar_deg=round(float(np.degrees(np.arcsin(np.clip(abs(v @ up), 0, 1)))), 2), mm_per_px=round(cm * 10 / bar, 5), base=c["current"], time=time.strftime("%Y-%m-%d %H:%M:%S"))
    ver = "c%03d" % len(c["axes"]); c["axes"][ver] = A; c["current"] = ver; return ver


def base(c):
    """画面に渡す、図の枠と画像の置き方。"""
    A = c["axes"][c["current"]]; w, h = c["size"]; P = to_mm(A, [[0, 0], [w, 0], [0, h], [w, h]]); s, r, u, B = A["s"], A["right"], A["up"], A["B"]; m = [s * r[0], -s * u[0], s * r[1], -s * u[1]]
    x = float(np.abs(P[:, 0]).max()); return dict(version=c["current"], name=c["name"], px=1, x0=-x, z0=float(P[:, 1].max()), nx=2 * x, nz=float(np.ptp(P[:, 1])), images=["原図"], measures={}, seen={}, sections=None,
                size=c["size"], matrix=m + [-(m[0] * B[0] + m[2] * B[1]), -(m[1] * B[0] + m[3] * B[1])], provisional=bool(A.get("provisional")))
