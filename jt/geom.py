"""点の並びと、曲線の節。"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as nd


def curve(nodes):
    """曲線の節 [x, z, 入る側の持ち手 x, z, 出る側の持ち手 x, z] → 0.5 mm ごとの点と、節の番号。"""
    N = np.asarray(nodes, float); pts, idx = [N[0, :2]], [0]
    for a, b in zip(N[:-1], N[1:]):
        c = np.array([a[:2], a[4:6], b[2:4], b[:2]]); n = min(max(3, int(np.ceil(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() / .5))), 1000); t = np.linspace(0, 1, n + 1)[1:, None]
        pts += list((1 - t) ** 3 * c[0] + 3 * t * (1 - t) ** 2 * c[1] + 3 * t * t * (1 - t) * c[2] + t ** 3 * c[3]); idx.append(len(pts) - 1)
    return np.round(pts, 3).tolist(), idx

def refit(P, idx):
    """点の並びに、idx の点を節とする曲線を当てる。"""
    P = np.asarray(P, float); N = [[*P[i], *P[i], *P[i]] for i in idx]
    for k, (i, j) in enumerate(zip(idx[:-1], idx[1:])):
        Q = P[i:j + 1]; t = (np.arange(len(Q)) / (len(Q) - 1))[:, None]; B = np.hstack([3 * t * (1 - t) ** 2, 3 * t * t * (1 - t)])
        c = np.linalg.lstsq(B, Q - (1 - t) ** 3 * Q[0] - t ** 3 * Q[-1], rcond=None)[0]; N[k][4:6] = c[0]; N[k + 1][2:4] = c[1]
    return np.round(N, 3).tolist()

def crossings(poly, z):
    P = np.asarray(poly, float); a, b = P[:-1], P[1:]; k = (a[:, 1] - z) * (b[:, 1] - z) <= 0; a, b = a[k], b[k]
    dz = b[:, 1] - a[:, 1]; t = np.where(np.abs(dz) < 1e-9, 0, (z - a[:, 1]) / np.where(np.abs(dz) < 1e-9, 1, dz)); return a[:, 0] + t * (b[:, 0] - a[:, 0])


def _chains(K):
    """細い線の絵 → 枝ごとに、端から順に並べた升。"""
    ys, xs = np.nonzero(K); at = {(y, x): i for i, (y, x) in enumerate(zip(ys.tolist(), xs.tolist()))}; N = [[] for _ in at]
    for (y, x), i in at.items():
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            j = at.get((y + dy, x + dx))
            if j is not None and not (dy and dx and ((y + dy, x) in at or (y, x + dx) in at)): N[i].append(j); N[j].append(i)      # 角を斜めに飛ばさない
    used, out = set(), []
    for i in sorted(range(len(N)), key=lambda i: len(N[i]) == 2):
        for j in N[i]:
            if (min(i, j), max(i, j)) in used: continue
            c = [i, j]; used.add((min(i, j), max(i, j)))
            while len(N[c[-1]]) == 2:
                k = N[c[-1]][0] if N[c[-1]][0] != c[-2] else N[c[-1]][1]; e = (min(c[-1], k), max(c[-1], k))
                if e in used: break
                used.add(e); c.append(k)
            out.append(np.array([(xs[k], ys[k]) for k in c], float))
    return out

def nodes(P, tol=.12):
    """点の並び → 曲線の節。tol（mm）より外れる所に節を足し、節のつながりをなめらかにする。"""
    idx = [0, len(P) - 1]
    for _ in range(12):
        N = np.array(refit(P, idx)); bad = []
        for k in range(1, len(N) - 1):
            i, o = N[k, :2] - N[k, 2:4], N[k, 4:6] - N[k, :2]; li, lo = np.linalg.norm(i), np.linalg.norm(o); u = i / (li + 1e-9) + o / (lo + 1e-9); u /= np.linalg.norm(u) + 1e-9; N[k, 2:4] = N[k, :2] - u * li; N[k, 4:6] = N[k, :2] + u * lo
        for k, (i, j) in enumerate(zip(idx[:-1], idx[1:])):
            if j - i < 8: continue
            t = np.linspace(0, 1, 60)[:, None]; B = (1 - t) ** 3 * N[k, :2] + 3 * t * (1 - t) ** 2 * N[k, 4:6] + 3 * t * t * (1 - t) * N[k + 1, 2:4] + t ** 3 * N[k + 1, :2]; e = np.sqrt(((P[i:j + 1, None] - B[None]) ** 2).sum(-1).min(1))
            if e.max() > tol: bad.append((i + j) // 2)
        if not bad: break
        idx = sorted(set(idx) | set(bad))
    return np.round(N, 3).tolist()

def corners(P, deg=50, reach=1.5, tol=.2):
    """手描きの点の並び → 曲線の節。はっきり折れる所（deg 度より大きい）は角の節にして、その間を nodes でつなぐ。"""
    P = np.asarray(P, float); P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.unique(np.r_[l, np.arange(0, l[-1], .4)]); at = lambda v: np.c_[np.interp(v, l, P[:, 0]), np.interp(v, l, P[:, 1])]; Q = at(u)
    a, z = Q - at(np.maximum(u - reach, 0)), at(np.minimum(u + reach, l[-1])) - Q; t = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(z[:, 1], z[:, 0]) - np.arctan2(a[:, 1], a[:, 0])))))); t[(u < reach) | (u > l[-1] - reach)] = 0
    K = [i for i in np.flatnonzero(t > deg) if t[i] >= t[np.abs(u - u[i]) <= reach].max()]; K = [i for n, i in enumerate(K) if not n or u[i] - u[K[n - 1]] > reach]; out = []
    for i, k in zip([0, *K], [*K, len(Q) - 1]):
        N = nodes(Q[i:k + 1], tol)
        if out: N[0][2:4] = out.pop()[2:4]
        out += N
    return out

def traced(P, step=.1):
    """人がなぞり、線へ寄せた点の並び → 曲線の節。等しい間隔に並べ直し、継ぎ目の段だけをならす。"""
    P = np.asarray(P, float)[:, :2]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; keep = np.r_[True, np.diff(l) > 1e-6]; P, l = P[keep], l[keep]
    if l[-1] < .3: raise ValueError("線が短すぎます")
    t = np.linspace(0, l[-1], max(int(l[-1] / step), 12)); return nodes(np.c_[tuple(D_along(np.interp(t, l, P[:, k]), .25 / step) for k in (0, 1))])

def D_along(v, s):
    """端で縮まないように、点対称に延ばしてからならす。"""
    n = min(int(3 * s), len(v) - 1); q = np.r_[2 * v[0] - v[n:0:-1], v, 2 * v[-1] - v[-2:-n - 2:-1]]; return nd.gaussian_filter1d(q, s, mode="nearest")[n:n + len(v)]
