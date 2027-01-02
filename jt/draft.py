"""自動の下書き。図の全体から拾った線を、場所から 外形線・断面・横線・そのほかの線 に振り分ける。

自信の低い線は入れない（画面では候補として残る）。下書きは、人が直す前提のもの。長さの単位は mm（実物の寸法）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import level as level_
from . import region
from . import sketch
from . import trace_case as T
from .geom import crossings

FLAT = 3.5          # この角度までのまっすぐな線を、横線の候補とする [度]
GAP = 6.0           # 線の切れ目をまたいでつなぐ、いちばん長い間
WIDE = .035         # 断面の輪を選ぶとき、囲む広さにかける重み（厚みの薄い輪を選ぶ）
BEAM = 400
BLANK = 1.5         # 原図に線の無い所が、これより長く続くときは結ばない（実物の mm）。中軸線に沿って閉じる所は別
FAINT = .25         # これより薄い所は、線が無いとみる（方眼を除いた後の濃さ）
TOUCH = .9          # 線の端がほかの線に付いているとみる間（実物の mm）
AXIS = 3.5          # 線の端が中軸線に付いているとみる間（実物の mm）。中軸線のそばは線が込み合い、手前で切れて拾われることがある
LINKS = 80          # 1 本の道につなぐ線の数の上限。毛羽の付く所で線が分かれるので、1 周が 20 本を超える図がある


def length(P): return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


class Piece:
    """拾った線の 1 本。P＝点の並び、dark＝濃さ、flat＝ほぼ水平でまっすぐ。"""
    def __init__(self, P, dark):
        self.P, self.dark, self.len = P, dark, length(P); v = P[-1] - P[0]; l = float(np.hypot(*v)) or 1e-9; u = v / l; off = float(np.abs((P - P[0]) @ [-u[1], u[0]]).max())
        self.straight = l > .97 * self.len and off < max(.35, .012 * l); self.flat = self.straight and abs(v[1]) < np.tan(np.radians(FLAT)) * abs(v[0]) + .05; self.upright = self.straight and abs(v[0]) < .25


def gather(case, c, hairs, near=None):
    """候補を集める。計測の毛羽（near に合うものは残す）と、方眼の目の残り（中軸線のほかの、まっすぐな縦の線）を除き、中軸線をまたぐ線は左右に分ける。"""
    A = c["axes"][c["current"]]; w, h = c["size"]
    if max(w, h) * A["s"] > sketch.LIMIT: raise ValueError("図の全体が実物の大きさで %d cm を超えるので、自動の下書きは使えません。「線を拾う」で範囲を分けて囲んでください" % (sketch.LIMIT / 10))
    L = sketch.find(case, c, T.to_mm(A, [[1, 1], [w - 1, 1], [w - 1, h - 1], [1, h - 1]]))["lines"]; out = []
    for q in L:
        P = sketch.smp(q["nodes"])
        if q.get("raw"): a, b = np.array(q["raw"]); P = a + np.linspace(0, 1, max(int(q["len"] / .15), 4) + 1)[:, None] * (b - a)      # 水平にそろえる前の、鉛筆の傾きのまま読む（そろえると、切れた線の続きが合わなくなる）
        if q.get("hair") and not hairs and not (near and near(P)): continue
        R = [P]; i = np.flatnonzero(P[:-1, 0] * P[1:, 0] < 0)
        if len(i) == 1 and min(abs(P[0, 0]), abs(P[-1, 0])) > 1.5: a, b = P[i[0]], P[i[0] + 1]; m = a + (b - a) * (a[0] / (a[0] - b[0])); R = [np.vstack([P[:i[0] + 1], m]), np.vstack([m, P[i[0] + 1:]])]
        for p in R:
            g = Piece(p, q["sure"])
            if g.upright and (abs(p[:, 0]).mean() < 1 or g.len < 60): continue
            out.append(g)
    return out


def blanks(case, c):
    """2 点をまっすぐ結んだとき、原図に鉛筆の線が無い所が、いちばん長く続く長さ（mm）を返す式。左右 0.6 mm までのずれは許す。"""
    A = c["axes"][c["current"]]; w, h = c["size"]; q = T.to_mm(A, [[1, 1], [w - 1, 1], [w - 1, h - 1], [1, h - 1]]); lo, hi = q.min(0) - 2, q.max(0) + 2; p = sketch.patch(case, A, lo, hi)
    def f(a, b):
        v = b - a; l = float(np.hypot(*v)); n = np.array([-v[1], v[0]]) / l; m = max(int(l / .15), 4); Y = (a + np.linspace(0, 1, m)[:, None] * v)[:, None] + np.linspace(-.6, .6, 9)[None, :, None] * n
        D_ = ndimage.map_coordinates(p, [(hi[1] - Y[..., 1]) * sketch.PX, (Y[..., 0] - lo[0]) * sketch.PX], order=1).max(1) < FAINT; run = best = 0
        for k in D_: run = run + 1 if k else 0; best = max(best, run)
        return best * l / (m - 1)
    return f


def knots(G, near=.9):
    """ほかの線の途中に端が付く所で、その線を分ける。"""
    E = [p for g in G for p in (g.P[0], g.P[-1])]; out = []; R = []
    for g in G:      # 曲がった線の端が、長い横線の手前で切れているとき、向きのまま 2.5 mm まで延ばす
        if g.len > 4 and not g.flat:
            for Q in (g.P, g.P[::-1]): v = Q[-1] - Q[max(0, len(Q) - 9)]; R.append((g, Q[-1] + np.arange(.3, 2.51, .1)[:, None] * v / (np.hypot(*v) + 1e-9)))
    for g in G:
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.P, axis=0), axis=1))]; at = []
        for e in E:
            d = np.linalg.norm(g.P - e, axis=1); k = int(d.argmin())
            if d[k] < near and 1.2 < l[k] < l[-1] - 1.2 and all(abs(l[k] - l[j]) > 1.2 for j in at): at.append(k)
        if g.flat and g.len > 8:
            for o, X in R:
                if o is g: continue
                d = np.linalg.norm(g.P[None] - X[:, None], axis=-1); j, k = np.unravel_index(int(d.argmin()), d.shape)
                if d[j, k] < .15 and 1.2 < l[k] < l[-1] - 1.2 and all(abs(l[k] - l[i]) > 1.2 for i in at): at.append(k)
        at = [0, *sorted(at), len(g.P) - 1]
        for a, z in zip(at, at[1:]):
            q = Piece(g.P[a:z + 1], g.dark); q.whole = g; out.append(q)
    return out


def walk(G, worth, close, axis=True, blank=None):
    """線の端をたどって、いちばんよい道を探す。close なら 1 周して閉じる輪、そうでなければ開いた道。戻り値＝(点数, [(番号, 向き)])。"""
    n = len(G)
    if not n: return None
    jump = np.zeros((2 * n, 2 * n), bool); X = np.array([p for g in G for p in (g.P[0], g.P[-1])]); D = np.linalg.norm(X[:, None] - X[None], axis=-1); cost = 2.5 * D + .25 * D ** 2; ok = D < GAP
    if blank is not None:
        for a, b in zip(*np.nonzero(np.triu(ok & (D > BLANK), 1))): ok[a, b] = ok[b, a] = blank(X[a], X[b]) <= BLANK
    if axis and close: a = np.abs(X[:, 0]) < AXIS; both = a[:, None] & a[None]; cost = np.where(both & (np.ptp(X[:, 1]) > 0), np.minimum(cost, 2 + .2 * D), cost); jump = both & (D > 1.5); ok |= both      # 中軸線のそばの端どうしは、中軸線に沿って閉じる。1 周のうち 1 回だけ
    u = np.array([(g.P[0] - g.P[min(12, len(g.P) - 1)], g.P[-1] - g.P[max(-13, -len(g.P))]) for g in G]).reshape(-1, 2); u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
    best, rings = None, []; area = lambda a, b: float((a[0] * b[1] - a[1] * b[0]) / 2); S = [sum(area(p, q) for p, q in zip(g.P[:-1:3], list(g.P[3::3]) + [g.P[-1]])) for g in G]
    starts = sorted(range(n), key=lambda i: -worth[i])[:6 if close else 10]
    for s in starts:
        if worth[s] <= 0: continue
        B = [(worth[s], ((s, 0),), S[s], False)]
        for _ in range(LINKS):
            N = {}
            for v, W, a, J in B:
                i, r = W[-1]; e = 2 * i + (0 if r else 1); first = 2 * W[0][0] + (1 if W[0][1] else 0); used = {j for j, _ in W}
                if close and ok[e, first] and not (J and jump[e, first]) and (len(W) > 1 or D[e, first] < GAP):
                    t = v - cost[e, first] - WIDE * abs(a + area(X[e], X[first]))
                    rings.append((t, W))
                elif not close and (best is None or v > best[0]): best = (v, W)
                for f in np.flatnonzero(ok[e]):
                    j = int(f) // 2
                    if j in used or J and jump[e, f]: continue
                    back = float(u[e] @ u[f]); w = W + ((j, int(f) % 2),); t = v + worth[j] - cost[e, f] - (8 if back > .6 and D[e, f] < 2 and not close else 0); k = (j, int(f) % 2, frozenset(used), J or bool(jump[e, f]))
                    if k not in N or t > N[k][0]: N[k] = (t, w, a + area(X[e], X[f]) + (-S[j] if f % 2 else S[j]), k[3])
            if not N: break
            B = sorted(N.values(), key=lambda q: -q[0])[:BEAM]
        if not close and best:      # 始めの線の反対の端からも延ばす
            W = best[1]
            if W[0][0] == s:
                B = [(best[0], tuple((i, 1 - r) for i, r in W[::-1]), 0)]
                for _ in range(LINKS):
                    N = []
                    for v, W, a in B:
                        i, r = W[-1]; e = 2 * i + (0 if r else 1); used = {j for j, _ in W}
                        if v > best[0]: best = (v, W)
                        for f in np.flatnonzero(ok[e]):
                            j = int(f) // 2
                            if j not in used: N.append((v + worth[j] - cost[e, f], W + ((j, int(f) % 2),), 0))
                    if not N: break
                    B = sorted(N, key=lambda q: -q[0])[:BEAM]
    if close:      # 自分と交わる輪は、面がうらがえって広さが小さく出るので、採らない
        seen = set()
        for t, W in sorted(rings, key=lambda q: -q[0])[:3000]:
            k = frozenset(i for i, _ in W)
            if k in seen: continue
            seen.add(k)
            if len(seen) > 80: break
            if not crossed(np.vstack(points(G, W))): return t, W
    return best


def straighten(G, W, worth):
    """輪が短い毛羽を伝って遠回りしている所を、その間を直接つなぐ短い線に置き換える。"""
    W = list(W)
    for g in sorted(range(len(G)), key=lambda i: -worth[i]):
        if worth[g] <= 0 or not 1.2 < G[g].len < 6 or any(i == g for i, _ in W): continue
        Q = points(G, W); n = len(W); best = None
        for a in range(n):
            for m in range(2, 6):
                if m > n - 3: break
                I = [(a + k) % n for k in range(m)]; l = sum(G[W[i][0]].len for i in I)
                if l > 18: break
                if l < 1.5 * G[g].len or not (G[W[I[0]][0]].straight and G[W[I[-1]][0]].straight): continue
                for r in (0, 1):
                    p = points(G, [(g, r)])[0]; d = max(np.linalg.norm(p[0] - Q[a - 1][-1]), np.linalg.norm(p[-1] - Q[(I[-1] + 1) % n][0]))
                    if d < TOUCH and (best is None or l > best[0]): best = (l, I, r)
        if best: _, I, r = best; W[I[0]] = (g, r); W = [q for k, q in enumerate(W) if k not in I[1:]]
    return W


def crossed(P):
    """輪が自分と交わるか（1.5 mm おきに見る）。"""
    P = np.vstack([P[::10], P[:1]]); a, b = P[:-1], P[1:]; d = lambda p, q, r: (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]); A, B, C, D = a[:, None], b[:, None], a[None], b[None]
    return bool(((d(A, B, C) * d(A, B, D) < -1e-6) & (d(C, D, A) * d(C, D, B) < -1e-6)).sum() > 2)


def taken(G, W):
    """もとの線の半分より多くを使ったもの。"""
    U = {}
    for i, _ in W: w = G[i].whole; U.setdefault(id(w), [w, 0])[1] += G[i].len
    return {k for k, (w, l) in U.items() if l > .5 * w.len}


def bars(G, worth, top=True, low=True, ends=None, base=None):
    """長い水平な線のうち、いちばん上・下のもの（底や頂の面）でないもの。輪郭の道には使わない。top・low＝いちばん上・下のものを使うか。ends＝下と上の高さが、断面から分かっているとき。base＝底の高さ（中軸線の下の端）が分かっているとき。"""
    C = [g for g in G if not g.flat and g.len > 8 and worth(g) > 4]; lo, hi = min((g.P[:, 1].min() for g in C), default=0), max((g.P[:, 1].max() for g in C), default=0)
    if ends: lo, hi = ends
    return lambda g: g.flat and g.len > 8 and not (low and g.P[:, 1].mean() < lo + .8 or top and g.P[:, 1].mean() > hi - .8 or base is not None and abs(g.P[np.abs(g.P[:, 0]).argmin(), 1] - base) < .8)


def skyline(G, ring):
    """外形線のありそうな所から、どれだけ離れているか（中央値）。断面があれば、その外側の線を左右に返した所を目安にする（目安だけで、形は写さない）。無ければ、同じ高さでいちばん外にある線。"""
    if ring is not None:
        M = (level_.outer(ring) * [-1, 1])[::4]; U = np.gradient(M, axis=0); U /= np.linalg.norm(U, axis=1)[:, None] + 1e-9
        def f(g):
            d = np.linalg.norm(g.P[::4, None] - M[None], axis=-1)
            if g.flat: return 1.75 * float(d.min(1).max())      # 水平な線は、端まで沿っているものだけ（稜の横線は、外形から内へ離れていく）
            u = np.gradient(g.P, axis=0)[::4]; u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
            k = d.argmin(1); on = (np.minimum(np.linalg.norm(M[k] - M[0], axis=1), np.linalg.norm(M[k] - M[-1], axis=1)) > 2) & (np.abs(M[k, 0]) > np.abs(M[:, 0]).min() + 3)      # 目安の端（割れた端も）のそばでは、向きを比べない
            return 9.0 if g.len > 3 and on.mean() > .5 and np.median(np.abs((u * U[k]).sum(1))[on]) < .5 else float(np.median(d.min(1)))      # 目安と向きが大きく違う線（割れ口など）は除く
        return f
    Z = {}
    for g in G:
        if not g.flat:
            for x, z in g.P: k = int(z // .5); Z[k] = max(Z.get(k, 0), abs(x))
    return lambda g: 0.0 if g.flat else float(np.median([Z.get(int(z // .5), 0) - abs(x) for x, z in g.P]))


def foot(G, ring):
    """左の外面の底の線：下に何も無く、中軸線の上で断面の底と出会う、水平な線。左右で底の高さが違う器では、断面を左右に返した所から離れる。"""
    if ring is None: return lambda g: False
    near = ring[np.abs(ring[:, 0]) < 1]; z0 = float(near[:, 1].min()) if len(near) else None
    def f(g):
        if z0 is None or not g.flat or g.len < 8: return False
        k = np.polyfit(g.P[:, 0], g.P[:, 1], 1)
        if abs(np.polyval(k, 0) - z0) > 2.5: return False
        x = np.arange(g.P[:, 0].min(), g.P[:, 0].max(), .5); under = np.zeros(len(x), bool)
        for o in G:
            if o is not g and o.len > 2: q = o.P[o.P[:, 1] < np.polyval(k, o.P[:, 0]) - .6]; under |= (np.abs(x[:, None] - q[None, ::3, 0]).min(1) < .5) if len(q) else False
        return under.mean() < .35
    return f


def trim(G, W):
    """外形線の端に付いた、向きの大きく変わる短いまっすぐな線（毛羽や引き出し線）を外す。"""
    W = list(W)
    for turn in (0, 1):
        while len(W) > 1:
            i, r = W[-1]; p = points(G, W[-1:])[0]; q = points(G, W[-2:-1])[0]; v, u = p[-1] - p[0], q[-1] - q[max(0, len(q) - 20)]; c = float(u @ v / (np.hypot(*u) * np.hypot(*v) + 1e-9))
            if not (G[i].straight and c < .8 and (G[i].len < 5.5 or G[i].flat and abs(p[-1, 0]) > abs(p[0, 0]))): break
            W.pop()
        W = [(i, 1 - r) for i, r in W[::-1]]
    return W


def points(G, W): return [G[i].P[::-1] if r else G[i].P for i, r in W]


def flats(G):
    """端が曲がって拾われた線のうち、ほぼ水平でまっすぐな部分（5 mm より長いもの）を、横線の候補として取り出す。"""
    out = []
    for g in G:
        if g.flat or g.len < 6: continue
        P = region.even(g.P, .1); k = 6; d = np.abs(P[k:, 1] - P[:-k, 1]) < .09 * np.abs(P[k:, 0] - P[:-k, 0]) + .03; L, n = ndimage.label(d)
        for i in range(1, n + 1):
            q = np.flatnonzero(L == i); R = P[q[0]:q[-1] + k + 1]
            if len(R) > 50: f = Piece(R, g.dark); out += [f] if f.flat else []
    return out


def level(G, side, edge, mid, S=None):
    """同じ高さの切れ切れの線を 1 本にまとめた横線。edge(z)＝外側の端の x（絶対値）。届いていないものは入れない。"""
    g = -1 if side == "o" else 1; F = sorted((q for q in G if q.flat and q.len > 1.5), key=lambda q: -q.len); used, out = set(), []
    for q in F:
        if id(q) in used: continue
        R = [q]; used.add(id(q))
        while True:
            X = np.vstack([r.P for r in R]); k = np.polyfit(X[:, 0], X[:, 1], 1) if np.ptp(X[:, 0]) > 8 else [0, X[:, 1].mean()]; new = [r for r in F if id(r) not in used and abs(np.polyval(k, r.P[:, 0]) - r.P[:, 1]).max() < .45 + .02 * max(0, r.P[:, 0].min() - X[:, 0].max(), X[:, 0].min() - r.P[:, 0].max()) and not any(min(r.P[:, 0].max(), s.P[:, 0].max()) - max(r.P[:, 0].min(), s.P[:, 0].min()) > 1 for s in R)]
            if not new: break
            r = min(new, key=lambda r: min(abs(r.P[:, 0].mean() - s.P[:, 0].mean()) for s in R)); R.append(r); used.add(id(r))
        I = sorted((float(np.abs(r.P[:, 0]).min()), float(np.abs(r.P[:, 0]).max())) for r in R); z = float(np.polyval(k, 0)); e = edge(float(np.polyval(k, g * I[-1][1])))
        if e is None: continue
        a, b = I[0][0], I[-1][1]; seen = sum(y - x for x, y in I)
        if b > e + 2.5: I = [(x, min(y, e)) for x, y in I if x < e - 1]; I or I.append((e, e)); b = I[-1][1]; a = I[0][0]; seen = sum(y - x for x, y in I)      # 外形の外まで引き出した線は、外形で止める
        if seen < .35 * (b - a) or seen < max(5, .22 * e) or max(r.dark for r in R) < .2 * mid: continue
        if a > max(6, .4 * e): continue      # 中軸線の側から始まらない線は、横線とみない
        if side == "i" and b < .4 * e: continue      # 中軸線のそばだけの短い線は、調整の範囲を示す矢印など
        if S is not None and 3.5 <= e - b:      # 外形までの残りに薄い続きがあれば、そこまで延ばす
            x = np.arange(b, e, .1); on = S.dark(np.c_[g * x, np.polyval(k, g * x)]) > max(1.2, .2 * mid); on = ndimage.binary_closing(np.pad(on, 8), np.ones(7))[8:-8]; L_, n = ndimage.label(on); R_ = [np.flatnonzero(L_ == i) for i in range(1, n + 1)]; R_ = [q for q in R_ if len(q) > 20]
            if R_ and sum(map(len, R_)) > .5 * len(x) and e - x[R_[-1][-1]] < 3.5: I += [(float(x[q[0]]), float(x[q[-1]])) for q in R_]; b = I[-1][1]
        a = 0.0; b = e if abs(e - b) < 3.5 else b; H = [(y / b, x / b) for (_, y), (x, _) in zip(I, I[1:]) if x - y > max(1.2, .018 * b)]
        out.append(dict(z=[float(np.polyval(k, 0)), float(np.polyval(k, g * b))], x=[0.0, g * b], cuts=[[round(p, 3), round(q, 3)] for p, q in H], seen=seen / b))
    return out


def make(case, c, hairs=False):
    """下書きの線の並び。入れられる線が無ければ空。"""
    G = [g for g in gather(case, c, hairs) if g.len > 1.2]; out = []
    if not G: return out
    mid = float(np.percentile(np.repeat([g.dark for g in G if not g.flat], [int(g.len) + 1 for g in G if not g.flat]), 65)) if any(not g.flat for g in G) else 1.0; K = knots(G); worth = lambda g: g.len * float(np.clip(2.2 * g.dark / mid - 1.2, -1, 1))
    # ---- 断面：右側で、線に囲まれた細長い面
    S = region.Sheet(case, c); ring, used, lines = None, set(), []; near = lambda g, Ps: bool(Ps) and np.mean(cKDTree(np.vstack(Ps)).query(g.P[::3])[0] < .6) > .6
    H = gather(case, c, True); I = region.rings(H); region.erase(S, H, I); F = region.section(S, [g for i, g in enumerate(H) if g.P[:, 0].max() > 0 and i not in I], mid)
    if F is not None:
        ring = F[0]; out.append(dict(kind="section", side="i", nodes=closed(ring))); Q = [ring]; used |= {id(g) for g in G if near(g, [ring])}
        for p in breaks(Q): out.append(dict(kind="line", pen="broken", side="i", nodes=sketch.shape(p, .15)[0]))
    # ---- 外形線：いちばん外側の線。断面の外側を左右に返した所を道しるべに、左側の鉛筆の線をたどる
    tip = None
    if ring is not None:      # 欠けた口縁・裾：断面は割れ口で閉じたまま、原図に点々のある外側だけを、補いの破線にする
        M0 = level_.outer(ring); tip = region.dotted(S, M0, sorted({round(float(np.polyval(k, abs(M0[0, 0]))), 2) for g in G if g.flat and g.len > 15 and g.P[:, 0].max() > 5 for k in [np.polyfit(g.P[:, 0], g.P[:, 1], 1)]}))
        if tip is not None: out.append(dict(kind="dash", pen="pd", side="i", nodes=sketch.shape(tip, .15)[0]))
    if ring is not None:
        M0 = (level_.outer(ring) if tip is None else np.vstack([tip[::-1], level_.outer(ring)[1:]])) * [-1, 1]; H = [float(np.polyval(k, M0[0, 0])) for g in G if g.flat and g.len > 15 for k in [np.polyfit(g.P[:, 0], g.P[:, 1], 1)]]; H = [z for z in H if abs(z - M0[0, 1]) < 2.5]
        W = region.follow(S, M0, mid, min(H, key=lambda z: abs(z - M0[0, 1])) if H else None)
        if W is not None:
            X = region.parts(S, W, mid)
            if sum(map(length, X)) > .3 * length(W): lines = X
    for P in lines: out.append(dict(kind="outline", side="o", nodes=sketch.shape(P, .15)[0]))
    used |= {id(g) for g in G if near(g, lines)}
    if ring is None:      # 閉じた断面が見つからない図（外面だけの図・割れて開いた図など）は、線の端から端へたどる
        R = [g for g in K if g.P[:, 0].mean() > 0 and g.P[:, 0].min() > -1]; L = [g for g in K if g.P[:, 0].mean() < 0 and g.P[:, 0].max() < 1]
        gap = blanks(case, c)
        # ---- 断面：右側で、いちばんよく続き、囲む幅の狭い輪
        ring, used = None, set(); W = max((w for top, low, base in ((1, 1, None), (0, 1, None), (1, 0, None), (1, 0, 0.0)) for bar in [bars(R, worth, top, low, base=base)] for w in [walk(R, [-12.0 if bar(g) else worth(g) for g in R], True, blank=gap)] if w), key=lambda w: w[0], default=None)      # 口縁の線や底の線が、断面の面のときと、断面と関わりのない線のときの両方を試す
        if W:
            W = (W[0], straighten(R, W[1], [worth(g) for g in R])); Q = points(R, W[1]); P = np.vstack(Q); jump = [float(np.linalg.norm(a[-1] - b[0])) for a, b in zip(Q, Q[1:] + Q[:1])]; near = [max(abs(a[-1][0]), abs(b[0][0])) < AXIS for a, b in zip(Q, Q[1:] + Q[:1])]; lost = sum(j for j, n in zip(jump, near) if not n); l = length(P); x, z = P.T; A = abs(float(np.sum(x * np.roll(z, -1) - z * np.roll(x, -1)) / 2)); thick = 2 * A / l
            if l > 30 and lost < .15 * l and 1 < thick < 25 and min(np.ptp(x), np.ptp(z)) > 5: ring = P; used |= taken(R, W[1])
        if ring is not None:
            out.append(dict(kind="section", side="i", nodes=closed(ring)))
            for p in breaks(Q): out.append(dict(kind="line", pen="broken", side="i", nodes=sketch.shape(p, .15)[0]))
        # ---- 外形線：左側で、いちばんよく続く道。長い水平な線は、いちばん下か上のものだけを入れる
        if ring is not None and not hairs:      # 両端がほかの線に付いていて、断面の外側を左右に返した所のそばにある線は、毛羽とみなされていても外形線の候補に戻す（毛羽は片方の端が離れている）
            M0 = level_.outer(ring) * [-1, 1]; B = np.vstack([g.P for g in G]); off = lambda X, Y: np.linalg.norm(X[:, None] - Y[None], axis=-1).min(1)
            side = lambda P: P[:, 0].max() < 1 and length(P) > 3 and off(P[[0, -1]], B).max() < TOUCH and off(P[::4], M0[::4]).max() < 3.5
            L = [g for g in knots([g for g in gather(case, c, False, side) if g.len > 1.2]) if g.P[:, 0].mean() < 0 and g.P[:, 0].max() < 1]
        far = skyline([g for g in L if worth(g) > 2], ring); bar = bars([g for g in L if far(g) < 5], worth, ends=None if ring is None else (float(ring[:, 1].min()), float(ring[:, 1].max()))); low = foot(L, ring); V = [max(worth(g), .6 * g.len) if low(g) else -12.0 if bar(g) or far(g) > 3.5 else max(worth(g), .6 * g.len if ring is not None and g.len > 5 and far(g) < 2 and g.dark > .4 * mid else -99) for g in L]; lines = []; ok = list(L)
        for _ in range(4):      # 途切れていれば、何本かに分けて入れる
            W = walk(ok, V, False, False, gap)
            if not W: break
            W = (W[0], trim(ok, W[1])); Q = points(ok, W[1]); P = np.vstack(Q); l = length(P); tall = float(np.ptp(P[:, 1]))
            if W[0] > .25 * l and l > 8 and (tall > 8 or lines and tall > 4):
                lines.append(P); out.append(dict(kind="outline", side="o", nodes=sketch.shape(P, .15)[0])); used |= taken(ok, W[1])
            keep = [i for i in range(len(ok)) if i not in {i for i, _ in W[1]}]; ok, V = [ok[i] for i in keep], [V[i] for i in keep]
    line = max(lines, key=lambda P: np.ptp(P[:, 1]), default=None)
    # ---- 横線
    if line is not None and ring is not None and np.ptp(line[:, 1]) < .8 * np.ptp(ring[:, 1]): line = ring      # 外形線が途切れている高さは、断面の外側までの長さで見る
    def outer(P):
        def f(z):
            x = [abs(v) for p in lines for v in crossings(p, z)]
            if x: return max(x)
            z = float(np.clip(z, P[:, 1].min() + .05, P[:, 1].max() - .05)); x = [abs(v) for v in crossings(P, z)]; return max(x) if x else None
        return f
    def inner(z): C = np.vstack([ring, ring[:1]]); z = float(np.clip(z, C[:, 1].min() + .05, C[:, 1].max() - .05)); x = [v for v in crossings(C, z) if v > 0]; return min(x) if x else None
    M = {}; z_ = np.r_[ring[:, 1], line[:, 1] if line is not None else []]; G = G + [f for f in flats([g for g in G if id(g) not in used]) if z_.min() < f.P[:, 1].mean() < z_.max()]      # 器の外に書かれた線は入れない
    if line is not None: M["o"] = level([g for g in G if id(g) not in used and g.P[:, 0].mean() < 0], "o", outer(line), mid, S)
    if ring is not None:
        M["i"] = level([g for g in G if id(g) not in used and g.P[:, 0].mean() > 0], "i", inner, mid, S)
        if line is None: M["o"] = level([g for g in G if id(g) not in used and g.P[:, 0].mean() < 0], "o", outer(ring), mid, S)
    tops = [(max if s else min)(v for v in E) for s in (1, 0) for E in [[float(P[:, 1].max() if s else P[:, 1].min()) for P in (line, ring) if P is not None]] if E]
    if lines and abs(lines[-1][-1, 0]) < 1 and len(tops) > 1: z = lines[-1][-1, 1]; tops = [v for v in tops if abs(v - z) > 4] or tops      # 底（頂）の面は、外形線がもう中軸線まで引いてある
    for side, H in M.items():
        for h in H:
            N = [[h["x"][k], h["z"][k]] for k in (0, 1)]; rim = (any(abs(h["z"][1] - t) < 1.3 for t in tops) or bool(lines) and side == "o" and min(np.linalg.norm(np.array([h["x"][1], h["z"][1]]) - p) for p in (lines[0][0], lines[-1][-1])) < 1.6) and h["seen"] > .5; q = dict(side=side, nodes=[[*p] * 3 for p in np.round(N, 3).tolist()])
            if rim: out.append(dict(q, kind="outline"))
            elif h["cuts"]: out.append(dict(q, kind="line", pen="hcut", cuts=h["cuts"]))
            else: out.append(dict(q, kind="line", pen="hsolid"))
    if ring is not None:      # 口縁・裾の線
        x, z = level_.outer(ring)[0] if tip is None else tip[-1]
        if tip is not None:      # 口縁の線は、補った口縁の手前で止める
            for q in out:
                N = q["nodes"]
                if q["side"] == "i" and len(N) == 2 and q["kind"] != "dash" and abs(N[1][1] - z) < 1 and N[1][0] > x - 1: N[1] = [round(float(x) - 1, 3), N[1][1]] * 3
        if x > 6 and (tip is not None or not any(q["kind"] == "outline" and len(q["nodes"]) == 2 and abs(q["nodes"][1][1] - z) < 2.5 and abs(q["nodes"][1][0]) > .8 * x and q["side"] == "i" for q in out)):
            k, clear = region.flatline(S, float(z), -.9 * x, .9 * x); e = inner(float(z)) if tip is None else float(x) - 1
            if clear > .8 and e:
                out = [q for q in out if not (len(q["nodes"]) == 2 and q["kind"] != "section" and abs(q["nodes"][1][1] - np.polyval(k, q["nodes"][1][0])) < .8)]
                left = min((P[[0, -1]][np.abs(P[[0, -1], 1] - np.polyval(k, -x)).argmin()] for P in lines), key=lambda p: abs(p[1] - np.polyval(k, -x)), default=None); a = float(left[0]) if left is not None and abs(left[1] - np.polyval(k, -x)) < 2 else -float(x)
                for s, v in (("o", a), ("i", float(e))): out.append(dict(kind="outline", side=s, nodes=[[*p] * 3 for p in np.round([[0, np.polyval(k, 0)], [v, np.polyval(k, v)]], 3).tolist()]))
    if ring is not None and lines:      # 割れて途切れた底（頂）の補い。波の線・文様は下書きに入れない（人が描く）
        a = min((P[k] for P in lines for k in (0, -1)), key=lambda p: abs(p[0])); b = level_.unbroken(level_.outer(ring), [sketch.smp(q["nodes"]) for q in out if q.get("pen") == "broken"])[-1]
        f = region.dashed(S, a, b)
        if f is not None:
            z = float(f(0)); out = [q for q in out if not (len(q["nodes"]) == 2 and q.get("pen") in ("hsolid", "hcut") and abs(q["nodes"][1][1] - z) < .8)]
            for s, e in (("o", a), ("i", b)): x = float(e[0]); d = 4 * float(f(x / 2)) - 3 * z - float(f(x)); q = z + d / 2; r = float(f(x)); out.append(dict(kind="dash", pen="pd", side=s, nodes=np.round([[0, z, 0, z, x / 3, z + (q - z) * 2 / 3], [x, r, x * 2 / 3, r + (q - r) * 2 / 3, x, r]], 3).tolist()))      # 緩い放物線を、そのまま 1 つの曲線にする
    return out


def closed(P):
    """輪にする。中軸線のそばの端は、中軸線に合わせる。"""
    P = P.copy(); n = len(P); k = np.flatnonzero(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1) > .4)
    for i in k:
        a, b = i, (i + 1) % n
        if abs(P[a][0]) < AXIS and abs(P[b][0]) < AXIS: P[a][0] = P[b][0] = 0.0
    if len(k): P = np.roll(P, -(int(k[0]) + 1), axis=0)
    N = [list(map(float, q)) for q in sketch.shape(P, .15)[0]]
    if np.hypot(N[0][0] - N[-1][0], N[0][1] - N[-1][1]) > .05: N[-1][4:] = N[-1][:2]; N[0][2:4] = N[0][:2]; N.append([*N[0][:2]] * 3)
    else: N[-1][:2] = N[0][:2]
    return N


def breaks(Q):
    """断面の輪のうち、割れた端とみられる所：短い間に、左右へ交互に 3 回より多く折れる所。"""
    P = np.vstack([*Q, Q[0][:1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; l += np.arange(len(l)) * 1e-9; s = np.arange(0, l[-1], .1); X = np.c_[np.interp(s, l, P[:, 0]), np.interp(s, l, P[:, 1])]; k = 8; f = np.roll(X, -k, 0) - X; b = X - np.roll(X, k, 0); g = np.degrees(np.arctan2(b[:, 0] * f[:, 1] - b[:, 1] * f[:, 0], (f * b).sum(1)))
    C = [i for i in range(k, len(g) - k) if abs(g[i]) > 40 and abs(g[i]) == np.abs(g[i - k:i + k + 1]).max() and X[i, 0] > 3]; out, run = [], []
    for i in C + [None]:
        if i is not None and run and g[i] * g[run[-1]] < 0 and i - run[-1] < 45: run.append(i); continue
        if len(run) >= 4 and np.linalg.norm(X[run[0]] - X[run[-1]]) < 20: out.append(X[run[0]:run[-1] + 1])
        run = [i]
    return out
