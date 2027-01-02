"""方眼紙などに鉛筆で描いた実測図（画像の資料）から、縮尺を読み、線の候補を拾う。

何の線か（外形線・断面・横線・調整）は区別しない。候補を選び、種類を決めるのは人。原図は書き換えない。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from . import geom
from . import trace_case as T

PX = 8.0           # 拾うときの細かさ [画素/mm]
LIMIT = 500.0      # 一度に囲める範囲 [mm]
FLOOR = .011       # 方眼の目を引いた後は地がほとんど平らになるので、これより小さな濃さの揺れは、線の手がかりにしない
LEVEL = 1.5        # この角度までのまっすぐな線は、水平（中軸線に直角）・垂直にそろえる [度]


def inks(im):
    """紙の色を引き、色のついた方眼と鉛筆に分ける。返すのは鉛筆の濃さと方眼の濃さ。"""
    a = np.asarray(im.convert("RGB"), "f4") + 1; step = max(1, int((a.shape[0] * a.shape[1] / 1e6) ** .5)); bg = np.percentile(a[::step, ::step].reshape(-1, 3), 85, axis=0); A = np.log(np.maximum(bg, 60) / a); s = A[::step, ::step].reshape(-1, 3); sat = s.max(1) - s.min(1); on = sat >= max(np.percentile(sat, 92), .04)
    if on.sum() < 50: return np.clip(A.mean(-1), 0, None), None
    g = np.median(s[on], axis=0); g = np.clip(g - g.min(), 0, None)
    if np.linalg.norm(g) < .02: return np.clip(A.mean(-1), 0, None), None      # 色のついた方眼が無い（灰色の紙をカラーで取り込んだものなど）
    g /= np.linalg.norm(g); M = np.stack([np.ones(3) / 3 ** .5, g], 1); W = np.linalg.pinv(M); X = A @ W.T.astype("f4"); return np.clip(X[..., 0], 0, None), np.clip(X[..., 1], 0, None)


def tilt(G):
    """方眼の横の線の傾き（度。右上がりが正）。少しずつ傾けて行ごとに平均し、線がいちばんくっきり出る角度を採る。"""
    h, w = G.shape; X = np.linspace(4, w - 5, 40).astype(int); C = [G[:, x - 3:x + 4].mean(1) for x in X]; y = np.arange(h)
    def sharp(d): P = np.mean([np.interp(y, y + np.tan(np.radians(d)) * (x - w / 2), c, np.nan, np.nan) for x, c in zip(X, C)], 0); P = P[np.isfinite(P)]; return np.std(P - nd.uniform_filter1d(P, 25)) if len(P) > 60 else 0
    d = max(np.arange(-3, 3.01, .1), key=sharp); return float(max(np.arange(d - .1, d + .101, .02), key=sharp))


def grid(G):
    """方眼の 1 目の間隔（画素）と、横の線の傾き（度。右上がりが正）。傾いたスキャンは、まっすぐに直してから目を読む。読めなければ None。"""
    d = tilt(G); h, w = G.shape; m = int(np.ceil(max(h, w) * np.sin(np.radians(abs(d))) / 2)) + 2; g = _grid(nd.rotate(G, -d, reshape=False, order=1, mode="nearest")[m:h - m, m:w - m]) if abs(d) > .2 and min(h, w) > 4 * m else _grid(G)
    return g and dict(g, deg=d)


def _grid(G):
    def peak(p):
        p = p - nd.uniform_filter1d(p, 101); n = 1 << 18; F = np.abs(np.fft.rfft(p * np.hanning(len(p)), n)); f = np.arange(len(F)) / n; F[(f < 1 / 60) | (f > .4)] = 0
        """いちばん細かい目（1 mm）。太い目の倍音も同じ所に重なるので、強い山のうち周波数の高いほうを採る。"""
        top = F.max(); L = [i for i in np.flatnonzero((F[1:-1] > F[:-2]) & (F[1:-1] >= F[2:])) + 1 if F[i] > .6 * top]; i = max(L); i = next((j for k in (4, 3, 2) for j in L if abs(f[i] / f[j] - k) < .03), i)      # 線のくっきりした方眼では、1 mm の倍音（1/2・1/3・1/4 mm）も強い。そのもとの 1 mm へ戻す
        return f[i], F[i] / (np.median(F[F > 0]) + 1e-9), f, F
    fx, qx, f, X = peak(G.mean(0)); fy, qy, _, Y = peak(G.mean(1))
    if min(qx, qy) >= 8 and abs(fx / fy - 1) > .03:      # 片方の向きで、5 mm・10 mm の太い目だけが強く出たとき。もう片方の目の細かさの所に山があれば、そちらを採る
        fine = max(fx, fy); F = X if fx < fy else Y; near = np.abs(f / fine - 1) < .02; v = F[near].max(); n = fine / min(fx, fy)
        if abs(n - round(n)) < .03 * n and v > 8 * np.median(F[F > 0]): other = float(f[near][F[near].argmax()]); fx, fy = (other, fy) if fx < fy else (fx, other)
    if min(qx, qy) < 8 or abs(fx / fy - 1) > .03: return None
    return dict(px=float(2 / (fx + fy)), ratio=float(fx / fy))


def ungrid(p, g, deep=1.3):
    """鉛筆の濃さに残った方眼の目を引く。方眼の向きにそろえて列ごと・行ごとに低めの値を採ると、図の端から端まで続く目だけが残り、鉛筆の線は残らない。
    目の上に重ねて引いた長い線（口縁の線・中軸線など）まで消さないよう、引く濃さは、10 mm ごとの目の濃さの中央値の deep 倍までにする。g＝grid() の戻り値。"""
    h, w = p.shape; t = np.radians(g["deg"]); m = int(np.ceil(max(h, w) * abs(np.sin(t)) / 2)) + 2; r = nd.rotate(p, -g["deg"], reshape=False, order=1, mode="nearest") if abs(g["deg"]) > .03 else p; n = max(int(10 * g["px"]), 8); out = p.copy()
    if min(h, w) < 4 * m or min(h, w) < 4 * n: return p
    y, x = np.mgrid[:h, :w].astype("f4"); y -= (h - 1) / 2; x -= (w - 1) / 2
    for ax, at, along in ((0, x * np.cos(t) - y * np.sin(t) + (w - 1) / 2, x * np.sin(t) + y * np.cos(t) + (h - 1) / 2), (1, x * np.sin(t) + y * np.cos(t) + (h - 1) / 2, x * np.cos(t) - y * np.sin(t) + (w - 1) / 2)):
        R = (r if ax == 0 else r.T)[m:-m]; k = max(1, int(len(R) / (4 * n))); E = np.linspace(0, len(R), k + 1).astype(int); V = np.array([np.percentile(R[i:j], 40, axis=0) for i, j in zip(E, E[1:])])      # スキャンの線は少しうねるので、4 cm ほどの帯に分けて読む
        V = np.clip(V - nd.percentile_filter(V, 25, (1, int(1.5 * g["px"]) | 1)), 0, None); top = float(np.median([V[:, i:i + n].max(1).mean() for i in range(0, V.shape[1] - n // 2, n)])); V = np.minimum(nd.maximum_filter1d(V, 3, axis=1) * 1.15, deep * top)
        out -= nd.map_coordinates(V, [np.clip((along - m) / (len(R) / k) - .5, 0, k - 1), at], order=1, mode="nearest").astype(p.dtype)
    return np.clip(out, 0, None)


def ridge(p, px, sizes=(.1, .16, .26)):
    """線らしさ（細い暗い筋ほど大きい）と、筋の向き。"""
    best = np.full(p.shape, -1e9, "f4"); ang = np.zeros(p.shape, "f4")
    for s in sizes:
        s = max(s * px, .8); xx, yy, xy = (nd.gaussian_filter(p, s, order=o) * s * s for o in ((0, 2), (2, 0), (1, 1))); d = np.sqrt((xx - yy) ** 2 / 4 + xy ** 2); v = -((xx + yy) / 2 - d); b = v > best; best[b] = v[b]; ang[b] = (np.degrees(np.arctan2(2 * xy, xx - yy)) / 2 - 90)[b]      # 筋に直角な向きから 90 度回す（画像の向き）
    return best, ang


def _flat(P, px):
    """端の 0.7 mm（交わる線に引かれて曲がる所）を除いて、まっすぐか。"""
    m = int(.7 * px); C = P[m:-m] if len(P) > 4 * px else P[:0]
    if not len(C): return None
    u = np.linalg.svd(C - C.mean(0), full_matrices=False)[2][0]; return u if np.percentile(np.abs((C - C.mean(0)) @ [-u[1], u[0]]), 95) < .14 * px else None


def _dir(P, e, k, u=None):
    if u is not None: return u * np.sign(u @ (P[0] - P[-1]) * (1 if e == 0 else -1))      # まっすぐな線は、全体の向き
    a = P[:k] if e == 0 else P[::-1][:k]; v = a[0] - a[-1]; return v / (np.linalg.norm(v) + 1e-9)


def _tie(L, gap, px):
    """向きの続く切れ端をつなぐ。枝分かれでは、いちばんまっすぐ続く組を先に選ぶ。"""
    from scipy.spatial import cKDTree
    k = max(int(1.0 * px), 5)
    while len(L) > 1:
        U = [_flat(P, px) for P in L]; Q = [(i, e, P[0 if e == 0 else -1], _dir(P, e, k, U[i])) for i, P in enumerate(L) for e in (0, 1)]; X = np.array([q[2] for q in Q]); C = []
        for a, z in cKDTree(X).query_pairs(gap):
            if Q[a][0] == Q[z][0]: continue
            d = X[z] - X[a]; r = float(np.linalg.norm(d)); c = float(-(Q[a][3] @ Q[z][3])); m = Q[a][3] - Q[z][3]; m /= np.linalg.norm(m) + 1e-9; near = r < .35 * px; fa, fz = U[Q[a][0]] is not None, U[Q[z][0]] is not None
            if c > (.985 if fa or fz else .75 if near else .9) and (near or m @ d > .85 * r): C.append(((1 - c) * 4 + r / gap, a, z))
        used, new = set(), []
        for _, a, z in sorted(C):
            i, j = Q[a][0], Q[z][0]
            if i in used or j in used: continue
            used |= {i, j}; new.append(np.r_[L[i] if Q[a][1] else L[i][::-1], L[j] if not Q[z][1] else L[j][::-1]])
        if not new: break
        L = [P for i, P in enumerate(L) if i not in used] + new
    return L


def strong(Z, m, px):
    """弱い所（4 より上）のうち、強い所（7 より上）につながり、小さすぎないものだけを残す。"""
    M, n = nd.label((Z > 4) & m, np.ones((3, 3)))
    if not n: return M > 0
    ok = (nd.maximum(Z, M, np.arange(1, n + 1)) > 7) & (np.bincount(M.ravel(), minlength=n + 1)[1:] > .12 * px * px); return np.r_[False, ok][M]


def inside(size, P):
    """囲みの中の画素。"""
    im = Image.new("1", size[::-1]); ImageDraw.Draw(im).polygon([tuple(map(float, q)) for q in P], fill=1); return np.array(im)


def thin(mask):
    """太さのある線を、1 画素の線にする（Zhang と Suen の方法）。"""
    image = np.pad(mask, 1).astype(np.uint8)
    while True:
        changed = False
        for turn in (0, 1):
            ys, xs = np.nonzero(image)
            around = [image[ys + dy, xs + dx] for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            ring = np.array(around + around[:1])
            count = ring[:-1].sum(0)
            steps = ((ring[:-1] == 0) & (ring[1:] == 1)).sum(0)
            n, e, s, w = around[0], around[2], around[4], around[6]
            free = (n * e * s == 0) & (e * s * w == 0) if turn == 0 else (n * e * w == 0) & (n * s * w == 0)
            drop = (count >= 2) & (count <= 6) & (steps == 1) & free
            image[ys[drop], xs[drop]] = 0
            changed |= bool(drop.any())
        if not changed:
            return image[1:-1, 1:-1].astype(bool)


def lines(p, px, mask=None):
    """鉛筆の濃さの絵 → 線（画素の並び）と確かさ。"""
    S, A = ridge(p, px); m = np.ones(p.shape, bool) if mask is None else mask; v = S[m]; noise = float(np.median(np.abs(v - np.median(v)))) * 1.48; Z = S / max(noise, FLOOR)
    on = strong(Z, m, px); L = [P for P in geom._chains(thin(on)) if len(P) >= 2]; free = [P for P in L if len(P) >= .5 * px]; return _tie(free, .9 * px, px), Z


def fine(P, Z, px):
    """線の真ん中へ寄せてから、ふるえをならす。"""
    s = .35 * px; Q = np.c_[tuple(geom.D_along(P[:, k], s) for k in (0, 1))]; t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; n = np.c_[-t[:, 1], t[:, 0]]; o = np.arange(-3, 3.1, .5) * px / 8; V = np.stack([nd.map_coordinates(Z, [P[:, 1] + k * n[:, 1], P[:, 0] + k * n[:, 0]], order=1, mode="nearest") for k in o]); W = np.clip(V - V.max(0) * .5, 0, None); d = (W * o[:, None]).sum(0) / (W.sum(0) + 1e-9); return P + n * nd.gaussian_filter1d(d, .15 * px, mode="nearest")[:, None]


def ends(F, px):
    """線の端の 0.6 mm は、交わる線に引かれて曲がる。その手前の向きのまま延ばした形に置き換える（大きく違う所は、ほんとうの角とみて残す）。"""
    m, k = int(.6 * px), int(1.5 * px); F = F.copy()
    if len(F) < 5 * px: return F
    for G in (F, F[::-1]):
        u = G[m] - G[m + k]; u /= np.linalg.norm(u) + 1e-9; d = G[:m] - G[m]; t = d @ u; X = G[m] + np.clip(t, 0, None)[:, None] * u
        if np.linalg.norm(G[0] - X[0]) < .5 * px and t[0] > .3 * m: G[:m] = X
    return F


def bends(P, deg=55, arm=3.5):
    """両側に arm（mm）以上続く、はっきりした角で分ける（線の端に引き出し線が付いている所など）。割れ口のぎざぎざは分けない。"""
    k, m = int(1.2 * PX), int(arm * PX); n = len(P)
    if n < 2 * m: return [P]
    f = P[2 * k:] - P[k:-k]; b = P[k:-k] - P[:-2 * k]; g = np.degrees(np.arccos(np.clip((f * b).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1))); cut = [0] + [i + k for i in range(len(g)) if g[i] > deg and m <= i + k <= n - m and g[i] == g[max(0, i - k):i + k + 1].max() and np.linalg.norm(P[i + k] - P[i + k - m]) > .85 * m and np.linalg.norm(P[i + k] - P[i + k + m - 1]) > .85 * m] + [n - 1]
    return [P[a:z + 1] for a, z in zip(cut, cut[1:]) if z - a > 3]


def shape(X, step):
    """点の並び（mm）→ 曲線の節。角では節を折り、まっすぐな線は 2 点にする。"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; keep = np.r_[True, np.diff(l) > 1e-6]; X, l = X[keep], l[keep]; n = max(int(l[-1] / .1), 12); t = np.linspace(0, l[-1], n + 1); X = np.c_[tuple(np.interp(t, l, X[:, k]) for k in (0, 1))]; m = 7 if l[-1] > 4 else 0; c = X - X[m:len(X) - m].mean(0); u = np.linalg.svd(c[m:len(c) - m], full_matrices=False)[2][0]; off = np.abs(c @ [-u[1], u[0]]); mid = off[m:len(off) - m]
    slant = np.degrees(np.arctan2(*np.abs(u)[::-1])); lim = max(.18, .002 * l[-1]) if min(slant, 90 - slant) < LEVEL else .07      # 斜めの線は、はっきりまっすぐなものだけ
    if np.percentile(mid, 95) < lim and mid.max() < .45 and off.max() < 1.2:      # まっすぐ
        r = c @ u; o = X[m:len(X) - m].mean(0); a, z = o + u * r.min(), o + u * r.max(); g = np.degrees(np.arctan2(*np.abs(u)[::-1])); how = "h" if g < LEVEL else "v" if g > 90 - LEVEL else "s"
        if l[-1] >= 3 and how == "h": a[1] = z[1] = o[1]
        if l[-1] >= 3 and how == "v": a[0] = z[0] = o[0]
        if (a[0] > z[0]) if abs(u[0]) >= abs(u[1]) else (a[1] < z[1]): a, z = z, a
        d = (z - a) / 3; return np.round([[*a, *a, *(a + d)], [*z, *(z - d), *z]], 3).tolist(), how
    k = 8; f = X[2 * k:] - X[k:-k]; b = X[k:-k] - X[:-2 * k]; g = np.degrees(np.arccos(np.clip((f * b).sum(1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1))) if len(X) > 2 * k + 2 else np.zeros(1); cut = [i + k for i in range(len(g)) if g[i] > 38 and g[i] == g[max(0, i - 6):i + 7].max()]; idx = [0]
    for i in cut:
        if i - idx[-1] >= 5: idx.append(i)
    if len(X) - 1 - idx[-1] < 5 and len(idx) > 1: idx.pop()
    idx.append(len(X) - 1); N = []
    for a, z in zip(idx, idx[1:]):
        P = X[a:z + 1]; P = np.c_[tuple(geom.D_along(P[:, q], min(2.5, len(P) / 6)) for q in (0, 1))]; P[0], P[-1] = X[a], X[z]; M = geom.nodes(P, .1)
        if N: M[0][2:4] = N[-1][2:4]; N[-1] = M[0]; N += M[1:]
        else: N = M
    return N, "c"


def slope(X, l):
    """まっすぐな線の、そろえる前の両端（左から右へ）。"""
    m = 7 * max(1, len(X) // max(int(l / .1), 1)) if l > 4 else 0; Y = X[m:len(X) - m]; o = Y.mean(0); u = np.linalg.svd(Y - o, full_matrices=False)[2][0]; r = (X - o) @ u; a, z = o + u * r.min(), o + u * r.max(); return np.round(sorted([a.tolist(), z.tolist()]), 3).tolist()


def patch(case, A, lo, hi):
    """今の合わせでの mm の範囲を、同じ向きに並べ直した鉛筆の濃さ。"""
    p = pencil(str(case / "source" / "画面用.png")); w, h = np.maximum(np.ceil((hi - lo) * PX).astype(int), 2); x, y = np.meshgrid(lo[0] + np.arange(w) / PX, hi[1] - np.arange(h) / PX); q = T.to_px(A, np.stack([x, y], -1).reshape(-1, 2)); r = 1 / (A["s"] * PX); g = nd.gaussian_filter(p, .5 * r) if r > 1.5 else p; return nd.map_coordinates(g, [q[:, 1] - .5, q[:, 0] - .5], order=1 if r > 1 else 3, mode="nearest").reshape(h, w)


_P = {}


def pencil(path):
    if path not in _P: Image.MAX_IMAGE_PIXELS = 400_000_000; _P.clear(); p, G = inks(Image.open(path)); g = None if G is None else grid(G); _P[path] = p if g is None else ungrid(p, g)
    return _P[path]


def up_(L, px): return [P for P in L if np.ptp(P[:, 1]) > 3 * px and np.ptp(P[:, 0]) < .06 * np.ptp(P[:, 1]) + .3 * px]


def propose(case, c):
    """方眼と、いちばん長い縦の線（中軸線の候補）から、合わせの 4 点を作る。決めるのは人。"""
    p, G = inks(Image.open(case / "source" / "画面用.png")); g = None if G is None else grid(G)
    if g is None: raise ValueError("方眼の目を読み取れませんでした。4 つの点を手で押してください")
    L, Z = lines(p, g["px"]); up = [P for P in L if abs(np.ptp(P[:, 1])) > 10 * g["px"] and np.ptp(P[:, 0]) < .03 * np.ptp(P[:, 1])]
    up = [P for P in up if 5 * g["px"] < P[:, 0].mean() < p.shape[1] - 5 * g["px"]]      # 紙の端（5 mm 以内）の影は、中軸線と取り違えない
    if not up: raise ValueError("中軸線らしい縦の線が見つかりませんでした。4 つの点を手で押してください")
    P = max(up, key=lambda P: np.ptp(P[:, 1])); k = np.polyfit(P[:, 1], P[:, 0], 1); y0, y1 = P[:, 1].min(), P[:, 1].max(); rest = [Q for Q in up_(L, g["px"]) if Q is not P]
    for _ in rest:      # ほかの線と交わって切れた続き（間が 1 mm まで）をつなぐ。破線の先は入れない
        for Q in rest:
            a, z = Q[:, 1].min(), Q[:, 1].max()
            if abs(np.polyval(k, Q[:, 1]) - Q[:, 0]).max() < .6 * g["px"] and a < y1 + g["px"] and z > y0 - g["px"]: y0, y1 = min(y0, a), max(y1, z)
    t = np.radians(g["deg"]); w = 100 * g["px"]; n = 10
    while w > .9 * c["size"][0] and n > 1: n -= 1; w = 10 * n * g["px"]
    m = np.array([c["size"][0] / 2, y1]); v = np.array([np.cos(t), -np.sin(t)]) * w / 2; A = c["axes"][c["current"]]; q = np.array([np.polyval(k, (y0 + y1) / 2), (y0 + y1) / 2]); n_ = np.array([np.sin(t), np.cos(t)]) * (y1 - y0) / 2      # 中軸線の向きは、描いた線の傾きでなく方眼に合わせる
    Q = np.array([q - n_, q + n_, m - v, m + v]) + .5
    return dict(pts=T.to_mm(A, Q).round(3).tolist(), cm=n, px=round(g["px"], 3), deg=round(g["deg"], 2), axis_deg=round(float(np.degrees(np.arctan(k[0]))), 2))


def _tree(X):
    from scipy.spatial import cKDTree
    return cKDTree(X)


def smp(N, step=.15):
    N=np.asarray(N,float); o=[N[:1,:2]]
    for a,b in zip(N,N[1:]):
        m=max(int(np.hypot(*(b[:2]-a[:2]))/step),4); t=np.arange(1,m+1)[:,None]/m; u=1-t; o.append(u**3*a[:2]+3*u*u*t*a[4:6]+3*u*t*t*b[2:4]+t**3*b[:2])
    return np.vstack(o)

def hairs(L, far=9.0, near=.9):
    """計測の毛羽：ほかの線に片方の端だけが付き、向きを変えて離れ、先がどこにも続かない、短くてまっすぐな線。返すのは線ごとの真偽。"""
    P=[smp(q["nodes"]) for q in L]; n=len(P); l=np.array([np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in P]); flat=np.array([min(np.ptp(p[:,0]),np.ptp(p[:,1]))<.03*v+.05 for p,v in zip(P,l)]); out=[False]*n
    if n<2: return out
    X=np.vstack(P); own=np.repeat(np.arange(n),[len(p) for p in P]); G=np.vstack([np.gradient(p,axis=0) for p in P]); G/=np.linalg.norm(G,axis=1)[:,None]+1e-9; T=_tree(X)
    for i,p in enumerate(P):
        if l[i]>far or np.hypot(*(p[0]-p[-1]))<.9*l[i]: continue
        def at(e): J=np.array([j for j in T.query_ball_point(e,near) if own[j]!=i],int); return J
        A,B=at(p[0]),at(p[-1]); hold=lambda J:J[~flat[own[J]]]      # 方眼の目かもしれない線は、先がふさがっている証拠にしない
        if len(hold(A)) and len(hold(B)): continue
        k=0 if len(hold(A)) else 1 if len(hold(B)) else 0 if len(A) and not len(B) else 1 if len(B) and not len(A) else None
        if k is None: continue
        a,z,J=(p[0],p[-1],A) if k==0 else (p[-1],p[0],B); H=hold(J); J=H if len(H) else J; J=J[l[own[J]]>max(3.0,.8*l[i])]
        if not len(J): continue
        v=(z-a)/(np.linalg.norm(z-a)+1e-9); bad=False
        for o in set(own[J]):
            m=J[own[J]==o]; j=m[np.linalg.norm(X[m]-a,axis=1).argmin()]; c=abs(G[j]@v); e=min(np.linalg.norm(P[o][0]-a),np.linalg.norm(P[o][-1]-a))<near*1.2
            if c>np.cos(np.radians(22)): bad=True
            if e:      # 相手の端：そのまま続く向きなら、1 本の線の切れ目
                q=P[o] if np.linalg.norm(P[o][0]-a)<np.linalg.norm(P[o][-1]-a) else P[o][::-1]; w=q[min(8,len(q)-1)]-q[0]; w/=np.linalg.norm(w)+1e-9; bad|=-(w@v)>np.cos(np.radians(38))
        O=set(own[A if k==0 else B]); o=own[J[0]]
        if len(O)==1 and min(np.linalg.norm(P[o][0]-a),np.linalg.norm(P[o][-1]-a))<near:      # 端どうしが角で会うだけの所：割れ口のぎざぎざや、中軸線で終わる波は残す
            if l[o]<7 or any(flat[j] and l[j]>20 and np.ptp(P[j][:,0])<1 and np.linalg.norm(P[j]-z,axis=1).min()<near for j in range(n)): continue
        if bad: continue
        if abs(v[1])<.06 and any(j!=i and flat[j] and l[j]>1.2 and np.ptp(q[:,1])<.3 and abs(q[:,1].mean()-p[:,1].mean())<.5 for j,q in enumerate(P)): continue      # 切れる横線の一部
        out[i]=True
    return out

def spurs(L, px=1.0, tail=9.0, near=.9):
    """線の端にくっついて拾われた毛羽を切り離す。端から tail（mm）までに、はっきり折れる角があり、そこに別の線の端が来ている所だけ。L は点の並びで、px は 1 mm あたりの点の単位。"""
    if not L: return L
    L=[np.asarray(p,float)/px for p in L]; rough=lambda p:p if px==1 else np.c_[tuple(nd.gaussian_filter1d(p[:,q],2.5,mode="nearest") for q in (0,1))]
    E=np.array([p[i] for p in L for i in (0,-1)]); own=np.repeat(np.arange(len(L)),2); out=[]
    for i,p in enumerate(L):
        for _ in (0,1):
            p=p[::-1]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            if s[-1]<6: continue
            r=rough(p); at=lambda v:np.array([np.interp(v,s,r[:,q]) for q in (0,1)]).T; u=np.arange(1.2,min(tail,s[-1]-1.5),.1)
            if not len(u): continue
            f,b=at(u+1.2)-at(u),at(u)-at(u-1.2); g=np.degrees(np.arccos(np.clip((f*b).sum(1)/(np.linalg.norm(f,axis=1)*np.linalg.norm(b,axis=1)+1e-9),-1,1))); j=int(g.argmax()); c=at(u[j:j+1])[0]
            if g[j]<42 or np.linalg.norm(c-p[0])<.93*u[j] or not (np.linalg.norm(E[own!=i]-c,axis=1)<near).any(): continue
            k=int(np.searchsorted(s,u[j])); out.append(p[:k+1]); p=p[k:]
        out.append(p)
    return [p*px for p in out]


def find(case, c, poly):
    """囲んだ範囲の線の候補。"""
    A = c["axes"][c["current"]]; Q = np.asarray(poly, float); lo, hi = Q.min(0) - 2, Q.max(0) + 2
    if min(hi - lo) < 6: raise ValueError("範囲が小さすぎます。もう少し広く囲んでください")
    if max(hi - lo) > LIMIT: raise ValueError("範囲が大きすぎます。一度に拾えるのは、実物の大きさで %d cm までです。範囲を分けて囲んでください" % (LIMIT / 10))
    p = patch(case, A, lo, hi); m = inside(p.shape, np.c_[(Q[:, 0] - lo[0]) * PX, (hi[1] - Q[:, 1]) * PX]); L, Z = lines(p, PX, m); out = []
    for P in spurs([q for P in L for q in bends(P)], PX):
        F = ends(fine(P, Z, PX), PX); X = np.c_[lo[0] + F[:, 0] / PX, hi[1] - F[:, 1] / PX]; l = float(np.linalg.norm(np.diff(X[::4], axis=0), axis=1).sum())
        if l < 1.2: continue
        N, how = shape(X, 1 / PX); out.append(dict(len=round(l, 1), sure=round(float(np.median(nd.map_coordinates(Z, [F[:, 1], F[:, 0]], order=1))) / 3.5, 2), seen=1.0, nodes=N, how=how, **({"raw": slope(X, l)} if how == "h" else {})))
    for q, h in zip(out, hairs(out)): q["hair"] = h
    out.sort(key=lambda q: -q["len"]); return dict(lines=out[:800], ways=[], deg=None, clear=None, rough=False, side="o", up=False, way="1", ink=True)


def chain(L, gap=2.0):
    """選んだ線のうち、端が gap（mm）以内のものを 1 本につなぐ（外形線用）。"""
    L = [[list(map(float, n)) for n in N] for N in L]; rev = lambda N: [[*n[:2], *n[4:6], *n[2:4]] for n in N[::-1]]; d = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))
    while len(L) > 1:
        C = [(d((M if e else rev(M))[-1], (N if f else rev(N))[0]), i, e, j, f) for i, M in enumerate(L) for j, N in enumerate(L) if i < j for e in (0, 1) for f in (0, 1)]; r, i, e, j, f = min(C)
        if r > gap: break
        M = L[i] if e else rev(L[i]); N = L[j] if f else rev(L[j]); p = [(M[-1][0] + N[0][0]) / 2, (M[-1][1] + N[0][1]) / 2]; a = [M[-1][2] - M[-1][0] + p[0], M[-1][3] - M[-1][1] + p[1]]; z = [N[0][4] - N[0][0] + p[0], N[0][5] - N[0][1] + p[1]]
        one = [[*p, *a, *z]] if r < .5 else [[*M[-1][:4], *M[-1][:2]], [*N[0][:2], *N[0][:2], *N[0][4:6]]]      # 離れている所は、段の角を残してまっすぐ結ぶ
        L = [x for k, x in enumerate(L) if k not in (i, j)] + [M[:-1] + one + N[1:]]
    return L


def loop(L):
    """選んだ線を端の近い順につなぎ、1 周して閉じた形にする（断面用）。間はまっすぐ結ぶ。"""
    L = [[list(map(float, n)) for n in N] for N in L]; rev = lambda N: [[*n[:2], *n[4:6], *n[2:4]] for n in N[::-1]]; d = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1])); i = max(range(len(L)), key=lambda i: len(L[i])); R = L.pop(i); gaps = []
    def link(a, b): a[4:6] = a[:2]; b[2:4] = b[:2]
    while L:
        r, i, f = min((d(R[-1], M[0]), i, f) for i, N in enumerate(L) for f, M in ((0, N), (1, rev(N)))); M = L.pop(i); M = rev(M) if f else M; gaps.append(r); link(R[-1], M[0]); R += M
    gaps.append(d(R[-1], R[0])); R[-1][4:6] = R[-1][:2]
    if gaps[-1] > .05: R.append([*R[0][:2]] * 3)
    return R, max(gaps)
