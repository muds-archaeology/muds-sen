"""線で閉じた範囲を塗る。

記録に残すのは、押した点と色だけ。塗る形は、そのときの線から毎回作る。線を直すと塗りも付いてくる。
線を消すなどして範囲が開いたときは塗らずに、開いていることを画面に知らせる。"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

STEP = .1                # 調べる目の細かさ（実物の mm）
GAP = 1.0                # これより狭い隙間は、閉じているとみなす（実物の mm）
COLORS = {"black": "#000", "gray": "#aaa", "light": "#ddd", "white": "#fff"}


def _walls(items, curve):
    """塗りを止める線（mm の点の並び）。"""
    L = []
    for q in items:
        if q.get("made") or q["layer"].endswith("試し") or q["layer"].startswith("砂粒"): continue
        for p in q["segs"] if q.get("segs") is not None else [q.get("nodes") or q["pts"]]:
            if len(p) < 2: continue
            X = np.asarray(curve(p)[0] if len(p[0]) == 6 else p, float)[:, :2]; L.append(np.vstack([X, X[:1]]) if q["fill"] or q.get("closed") else X)
    return L


def _simple(P, e):
    """階段状の縁を、e より離れない折れ線に直す。"""
    keep = np.zeros(len(P), bool); keep[[0, -1]] = True; K = [(0, len(P) - 1)]
    while K:
        a, b = K.pop()
        if b - a < 2: continue
        v = P[b] - P[a]; l = np.hypot(*v); W = P[a + 1:b] - P[a]; d = np.abs(W[:, 0] * v[1] - W[:, 1] * v[0]) / l if l > 1e-9 else np.hypot(*W.T); i = int(d.argmax())
        if d[i] > e: i += a + 1; keep[i] = True; K += [(a, i), (i, b)]
    return P[keep]


def _loops(M):
    """塗る目の集まり M の縁をたどる。→ 閉じた並び（目の角の番号）。穴は逆回りになる。"""
    Z = np.pad(M, 1); E = {}
    for dz, dx, a, b in ((-1, 0, (0, 0), (0, 1)), (0, 1, (0, 1), (1, 1)), (1, 0, (1, 1), (1, 0)), (0, -1, (1, 0), (0, 0))):
        for r, c in zip(*np.nonzero(Z & ~np.roll(Z, (-dz, -dx), (0, 1)))): E.setdefault((r + a[0], c + a[1]), []).append((r + b[0], c + b[1]))
    out = []
    while E:
        s = next(iter(E)); p, L = s, [s]
        while True:
            n = E[p].pop()
            if not E[p]: del E[p]
            L.append(n); p = n
            if p == s: break
        out.append(np.array(L, float) - 1)
    return out


class Board:
    def __init__(self, items, curve):
        self.L = _walls(items, curve); P = np.vstack(self.L) if self.L else np.zeros((1, 2)); self.o = P.min(0) - 3; self.n = np.minimum(((P.max(0) - self.o + 3) / STEP).astype(int) + 1, 12000); self.lab = {}

    def label(self, wide):
        if wide not in self.lab:
            im = Image.new("1", tuple(int(v) for v in self.n)); d = ImageDraw.Draw(im)
            for p in self.L: d.line([tuple(v) for v in np.round((p - self.o) / STEP).tolist()], fill=1)
            W = np.array(im); W = ndimage.binary_dilation(W, np.ones((3, 3)), iterations=wide) if wide else W; self.lab[wide] = ndimage.label(~W)[0]
        return self.lab[wide]

    def region(self, p):
        """点 p を囲む範囲。→ 塗る形（閉じた線の並び）。開いていれば None。"""
        c, r = (int(round(v)) for v in (np.asarray(p, float) - self.o) / STEP)
        if not (0 <= c < self.n[0] and 0 <= r < self.n[1]): return None
        for wide in (0, int(round(GAP / STEP / 2))):
            B = self.label(wide); i = B[r, c]
            if not i:      # 線の上を押したとき：すぐそばの範囲
                w = wide + 3; r0, c0 = max(r - w, 0), max(c - w, 0); N = B[r0:r + w + 1, c0:c + w + 1]; Y, X = np.nonzero(N)
                if not len(Y): continue
                k = int(np.hypot(Y + r0 - r, X + c0 - c).argmin()); i = N[Y[k], X[k]]
            if i == B[0, 0]: continue
            Y, X = np.nonzero(B == i); w = wide + 2; r0, c0 = max(Y.min() - w, 0), max(X.min() - w, 0); M = B[r0:Y.max() + w + 1, c0:X.max() + w + 1] == i; M = ndimage.binary_dilation(M, np.ones((3, 3)), iterations=wide + 1)
            return [np.round(_simple(q[:, ::-1] + (c0 - .5, r0 - .5), .8) * STEP + self.o, 3).tolist() for q in _loops(M) if len(q) > 12]
        return None


def last(st): return next((o for o in reversed(st["ops"][:st["n"]]) if o["op"] == "fill"), None)


def put(out, K, curve, layer):
    """記録 K（[x, z, 色]）の塗りを図に足す。→ 画面に返す [[x, z, 色, 閉じているか]]。"""
    if not K: return []
    B = Board(out, curve); R = []; under, over = [], []; sec = [np.asarray(q["pts"], float) for q in out if q["layer"] == "断面" and q["fill"]]
    from .pens import within
    for x, z, c in K:
        G = B.region([x, z]); R.append([round(x, 3), round(z, 3), c, bool(G)])
        if G: (over if any(within(s, [[x, z]])[0] for s in sec) else under).append(dict(polys=G, grp=layer, nodes=None, layer="塗り", who="human", pts=max(G, key=len), w=None, dash=None, fill=COLORS[c], id=None))
    i = next((k + 1 for k in range(len(out) - 1, -1, -1) if out[k]["layer"] == "断面" and out[k]["fill"]), 0); out[i:i] = over; out[0:0] = under; return R
