"""線の分割と統合の計算。
どちらも、引いてある線の形は動かさない。座標は図の上の mm。N＝曲線の節（drawing.curve と同じ形）、P＝点の並び。
"""
import numpy as np

from . import drawing as D
from . import geom as G0

LEAST = .3      # これより短い切れ端はつくらない（mm）
SAME = .02      # 端どうしがこれより近ければ、同じ点とみなす（mm）


def length(P): P = np.asarray(P, float); return np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


def foot(P, q):
    """線の上で q にいちばん近い所。描き出しからの長さで返す。"""
    P = np.asarray(P, float); a, v = P[:-1], np.diff(P, axis=0); t = np.clip(((np.asarray(q, float) - a) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12), 0, 1)
    i = int(np.hypot(*(a + v * t[:, None] - q).T).argmin()); u = length(P); return float(u[i] + t[i] * (u[i + 1] - u[i]))


def _sub(c, a, b):
    """3 次の曲線 1 区間の、a〜b の部分。"""
    def cut(c, t): p = [c]; [p.append(p[-1][:-1] * (1 - t) + p[-1][1:] * t) for _ in range(3)]; return np.array([q[0] for q in p]), np.array([q[-1] for q in p[::-1]])
    if b < 1: c = cut(c, b)[0]
    return cut(c, a / b)[1] if a > 0 else c


def part(P, N, a, b):
    """描き出しから長さ a〜b の部分。戻り値＝(P, N)。"""
    P = np.asarray(P, float)
    if N is None:
        u = length(P); at = lambda v: [np.interp(v, u, P[:, i]) for i in (0, 1)]; return np.vstack([at(a), P[(u > a + 1e-6) & (u < b - 1e-6)], at(b)]), None
    N = np.asarray(N, float); Q, idx = G0.curve(N); u = length(Q); C = []
    pos = lambda v: float(np.interp(v, u, np.arange(len(u)))); f, g = pos(a), pos(b)
    for k, (i, j) in enumerate(zip(idx[:-1], idx[1:])):
        s, e = np.clip([(f - i) / (j - i), (g - i) / (j - i)], 0, 1); s, e = (0. if s < 1e-3 else s), (1. if e > 1 - 1e-3 else e)
        if e - s > 1e-3: C.append(_sub(np.array([N[k, :2], N[k, 4:6], N[k + 1, 2:4], N[k + 1, :2]]), s, e))
    M = [[*C[0][0], *C[0][0], *C[0][1]]] + [[*q[0], *p[2], *q[1]] for p, q in zip(C, C[1:])] + [[*C[-1][3], *C[-1][2], *C[-1][3]]]
    return np.array(G0.curve(M)[0]), np.array(M)


def back(P, N): return np.asarray(P)[::-1], None if N is None else np.asarray(N)[::-1][:, [0, 1, 4, 5, 2, 3]]


def gaps(s, P):
    """切れる線の切れ目を、描き出しからの長さの並びで返す。"""
    if not s.get("cut") or s.get("pen") != "hcut": return []
    d = D.cut_dash(s, P, 1.0)
    if not d: return []
    t = np.r_[0, np.cumsum(d[:-1])]; return [[float(a), float(b)] for a, b in zip(t[1::2], t[2::2])]


def share(G, P):
    """切れ目の長さの並び → 記録に残す割合（中軸線の側から）。"""
    P = np.asarray(P, float); l = length(P)[-1]; C = [[a / l, b / l] for a, b in G]
    return [[round(float(v), 5) for v in c] for c in ([[1 - b, 1 - a] for a, b in C[::-1]] if abs(P[0][0]) > abs(P[-1][0]) else C)]


def look(G, P): return dict(cut=True, cuts=share(G, P)) if G else dict(cut=False)


def split(s, P, N, q):
    """線 s を q の所で分ける。戻り値＝[(P, N, 切れ方)]。閉じた線は、そこで開いた 1 本になる。"""
    P = np.asarray(P, float) if N is None else np.array(G0.curve(N)[0]); l = float(length(P)[-1]); a = b = foot(P, q)
    if s.get("closed"):
        if min(a, l - a) < SAME: return [(P, N, {})]
        return [(*join([part(P, N, a, l), part(P, N, 0, a)])[:2], {})]
    G = gaps(s, P)
    for g in G:
        if g[0] <= a <= g[1]: a, b = g      # 切れ目の中で分けたときは、切れ目の両側を端にする
    if a < LEAST or l - b < LEAST: raise ValueError("線の端に近すぎます。もう少し内側を押してください")
    out = []
    for x, z in ((0, a), (b, l)):
        p, n = part(P, N, x, z); w = {} if s.get("pen") != "hcut" else look([[g[0] - x, g[1] - x] for g in G if g[0] >= x - 1e-6 and g[1] <= z + 1e-6 and not (g[0] == a and g[1] == b)], p); out.append((p, n, w))
    return out


def join(L):
    """並んだ線を順につなぐ。離れている所は直線で結ぶ。戻り値＝(P, N, 結んだ所の長さの並び, 各線の始まりの長さ)。"""
    if any(n is None for _, n in L): L = [(p, None) for p, _ in L]      # 手描きが混じれば、点の並びでつなぐ
    P, N, G, U = np.asarray(L[0][0], float), L[0][1], [], [0.0]
    for p, n in L[1:]:
        p = np.asarray(p, float); near = np.hypot(*(p[0] - P[-1])) < SAME; u = float(length(P)[-1]); d = float(np.hypot(*(p[0] - P[-1])))
        if not near: G.append([u, u + d])
        U.append(u + (0 if near else d)); P = np.vstack([P, p[1:] if near else p])
        if N is not None: N = np.vstack([N[:-1], [[*N[-1, :4], *n[0, 4:6]]], n[1:]]) if near else np.vstack([N, n])
    return P, N, G, U


def unite(L, cut=False):
    """L＝[(s, P, N)]。いちばん近い端どうしから順につないで 1 本にする。向きは、はじめの線に合わせる。cut＝離れた所を切れ目にする（ロクロ目）。戻り値＝(P, N, 切れ方)。"""
    P = [np.asarray(p, float) if n is None else np.array(G0.curve(n)[0]) for _, p, n in L]; C = [[(i, False)] for i in range(len(L))]; end = lambda c, last: P[c[-1 if last else 0][0]][-1 if last != c[-1 if last else 0][1] else 0]
    while len(C) > 1:
        _, i, j, x, y = min((float(np.hypot(*(end(C[i], x) - end(C[j], y)))), i, j, x, y) for i in range(len(C)) for j in range(i + 1, len(C)) for x in (True, False) for y in (False, True))
        turn = lambda c: [(k, not r) for k, r in c[::-1]]; a, b = C[i] if x else turn(C[i]), turn(C[j]) if y else C[j]; C = [c for k, c in enumerate(C) if k not in (i, j)] + [a + b]
    c = C[0]; c = [(k, not r) for k, r in c[::-1]] if dict(c)[0] else c
    p, n, G, U = join([back(P[k], L[k][2]) if r else (P[k], L[k][2]) for k, r in c])
    if not cut: return p, n, {}
    for (k, r), u in zip(c, U):
        l = float(length(P[k])[-1]); G += [[u + l - b, u + l - a] if r else [u + a, u + b] for a, b in gaps(L[k][0], P[k])]
    return p, n, look(sorted(G), p)
