"""線の変化点（向きが折れる所）を探す。断面は一周ぶん調べるので、口縁や割れ口の角も入る。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

STEP = .1                # 調べる点の間隔（mm）
WINS = (.8, 1.6, 3.0)    # 前後に見る長さ（mm）。短いほうは鋭い角、長いほうはなだらかな折れを拾う
LEAST = 6.0              # はじめに拾う折れの下限（度）
SOFT = ((3.0, 6.0, 10.0), 2.0)     # 次に、長い幅で見て拾う、なだらかな折れ（内面に多い）と、その下限（度）
NEAR = 1.2               # これより近い 2 点は、強いほうだけを残す（mm）


@lru_cache(maxsize=128)
def _find(raw, loop):
    P = np.frombuffer(raw).reshape(-1, 2); d = np.linalg.norm(np.diff(P, axis=0), axis=1); P = P[np.r_[True, d > 1e-9]]
    if len(P) < 3: return ()
    if loop and np.hypot(*(P[0] - P[-1])) > 1e-6: P = np.vstack([P, P[:1]])
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = int(l[-1] / STEP)
    if n < 20: return ()
    t = np.linspace(0, l[-1], n + 1); Q = np.c_[np.interp(t, l, P[:, 0]), np.interp(t, l, P[:, 1])]; Q = Q[:-1] if loop else Q; m = len(Q); keep = []
    for w, least in (*((w, LEAST) for w in WINS), *((w, SOFT[1]) for w in SOFT[0])):
        k = max(int(round(w / STEP)), 2)
        if m < 4 * k: continue
        i = np.arange(m) if loop else np.arange(k, m - k); a = Q[i] - Q[(i - k) % m]; b = Q[(i + k) % m] - Q[i]
        g = np.zeros(m); g[i] = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))); h = np.abs(g); far = lambda p, q: min(abs(p - q), m - abs(p - q)) if loop else abs(p - q)
        for j in np.argsort(-h):
            if h[j] < least: break
            near = np.arange(j - 4 * k, j + 4 * k + 1); near = near % m if loop else near[(near >= 0) & (near < m)]
            if h[j] < h[near[np.abs(near - j) <= k]].max() or h[j] - abs(float(np.median(g[near]))) < least: continue      # まわりの丸みの分は引いて見る
            if all(far(j, q[0]) * STEP > max(NEAR, w * .8) for q in keep): keep.append((int(j), float(h[j] - abs(float(np.median(g[near]))))))
    return tuple((round(float(Q[j, 0]), 2), round(float(Q[j, 1]), 2), round(a, 1)) for j, a in sorted(keep))


def find(P, loop=False):
    """線 P（mm）の変化点 [(x, z, 折れの角度)]。loop＝閉じた線。"""
    P = np.ascontiguousarray(np.asarray(P, float)[:, :2]); return _find(P.tobytes(), bool(loop))


def _off(P, p):
    """点 p から線 P までの距離。"""
    P = np.asarray(P, float)[:, :2]; a, d = P[:-1], np.diff(P, axis=0); s = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)[:, None]; return float(np.linalg.norm(a + s * d - p, axis=1).min())


def of_items(items, curve, outline):
    """図の外形線と断面の変化点 [[x, z, 角度, s＝断面・o＝外形線, 線の番号]]。破損面で形を変えた断面は、もとの縁で調べる。"""
    out = []
    for q in items:
        sec = q["layer"] == "断面" and bool(q["fill"])
        if not sec and (q.get("sec") or not outline(q)): continue      # 断面の縁を分けた線は、塗りの形（1 周）で調べる
        N = q.get("base") or q.get("nodes"); P = curve(N)[0] if N else q["pts"]
        if len(P) < 3: continue
        V = find(P, sec or bool(q.get("closed")))
        if q.get("base") and V: V = [v for v in V if _off(q["pts"], v[:2]) < .05]      # 破損面に替えて見えなくなった縁の印は出さない
        M = [m for m in items if m.get("sec") and not m.get("polys")] if q.get("made") else []
        out += [[*v, "s" if sec else "o", min(M, key=lambda m: _off(m["pts"], v[:2]))["id"] if M else q["id"]] for v in V]
    return out


REACH = 4.0              # 角を立てるとき、変化点の両脇で形を変える長さ（mm）。となりの変化点や線の端が近ければ、短くする


def _flank(Q, m, inward):
    """変化点 Q[0] から離れていく点の並び → 3 次曲線 1 本。Q[0] と端の位置・端の向きは変えず、途中だけを inward の側へ m（mm）寄せる。"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = (l / l[-1])[:, None]; B = np.hstack([3 * t * (1 - t) ** 2, 3 * t * t * (1 - t)])
    c = np.linalg.lstsq(B, Q - (1 - t) ** 3 * Q[0] - t ** 3 * Q[-1], rcond=None)[0]; d = Q[-1] - Q[0]; n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-12); n = n if n @ inward > 0 else -n
    for g in (.98, .9, .8, .65, .5, .25, 0):      # 曲線の当てはめの誤差も入れて、m を超えないようにする
        h = c[0] + n * m * g * 9 / 4; X = (1 - t) ** 3 * Q[0] + 3 * t * (1 - t) ** 2 * h + 3 * t * t * (1 - t) * c[1] + t ** 3 * Q[-1]; e = float(np.linalg.norm(X - Q, axis=1).max())
        if e <= m: return np.array([Q[0], h, c[1], Q[-1]]), e
    return None, 0.0


def sharpen(P, at, mm, loop=False):
    """線 P の、点 at の所で角を立てる。変化点の位置は動かさず、両脇だけを折れの内側へ mm まで寄せる。→ [(始め, 終わり, 3 次曲線)]（距離は P に沿った mm）と、動いた最大の量。"""
    P = np.asarray(P, float)[:, :2]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; keep = np.r_[True, np.diff(l) > 1e-9]; P, l = P[keep], l[keep]; T = l[-1]; out, big = [], 0.0
    if T < 1: return out, big
    f = lambda v: np.c_[np.interp(np.mod(v, T) if loop else v, l, P[:, 0]), np.interp(np.mod(v, T) if loop else v, l, P[:, 1])]; u = np.linspace(0, T, int(T / .05) + 2); U = f(u); K = []
    for p in at:
        d = np.hypot(*(U - p).T); i = int(d.argmin())
        if d[i] < .4: K.append(float(u[i]))
    K = sorted(K); K = [k for i, k in enumerate(K) if not i or k - K[i - 1] > .5]
    for i, s in enumerate(K):
        lo = (K[i - 1] - (T if i == 0 else 0)) if loop else K[i - 1] if i else None; hi = (K[(i + 1) % len(K)] + (T if i == len(K) - 1 else 0)) if loop else K[i + 1] if i < len(K) - 1 else None
        a = min(REACH, (s - lo) * .48 if lo is not None else s); b = min(REACH, (hi - s) * .48 if hi is not None else T - s)
        if min(a, b) < .6: continue
        A, B = f(s + np.linspace(0, -a, 60)), f(s + np.linspace(0, b, 60)); w = (A[-1] - A[0]) / a + (B[-1] - B[0]) / b
        if np.hypot(*w) < .02: continue      # ほとんど折れていない
        for Q, L, g in ((A, a, -1), (B, b, 1)):
            c, e = _flank(Q, min(mm, L * .08), w)
            if c is not None: big = max(big, e); out.append((s - a, s, c[::-1]) if g < 0 else (s, s + b, c))
    return out, big


def kick(q, curve, part, at, mm):
    """図の線 q に、角を立てた形 q["kick"] を添える。もとの形（pts・nodes）は変えない。→ 動いた最大の量（mm）。"""
    sec = bool(q["fill"]); loop = sec or bool(q.get("closed")); segs = q.get("segs"); big = 0.0
    if q.get("polys") is not None or not len(at): return big
    def one(pts, nodes, loop):
        X = np.asarray(curve(nodes)[0] if nodes else pts, float)
        if loop and np.hypot(*(X[0] - X[-1])) > 1e-6: X = np.vstack([X, X[:1]]); nodes = None
        R_, e = sharpen(X, at, mm, loop)
        if not R_: return None, 0.0
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; T = float(l[-1]); out = []
        def add(N):
            N = [list(map(float, n)) for n in N]
            if out: out[-1][4:6] = N[0][4:6]; N = N[1:]
            out.extend(N)
        def keep(a, b):
            if b - a < 1e-3: return
            for s, t in (((a, b),) if a >= 0 and b <= T else ((a + T, T), (0, b)) if a < 0 else ((a, T), (0, b - T))):
                if t - s < 1e-3: continue
                x, n = part(X.tolist(), nodes, s, t); add(n if n is not None else [[*p, *(p + ((x[i - 1] - p) / 3 if i else 0)), *(p + ((x[i + 1] - p) / 3 if i < len(x) - 1 else 0))] for x in [np.asarray(x, float)] for i, p in enumerate(x)])
        R_.sort(key=lambda r: r[0]); v = v0 = R_[0][0] if loop else 0.0
        for a, b, c in R_: keep(v, a); add([[*c[0], *c[0], *c[1]], [*c[3], *c[2], *c[3]]]); v = b
        keep(v, v0 + T if loop else T); return [[round(x, 3) for x in n] for n in out], e
    if segs is not None:
        G = [one(None, p, False) if len(p[0]) == 6 else one(p, None, False) for p in segs]; big = max([e for _, e in G], default=0.0)
        if big: q["kick"] = dict(segs=[g or p for (g, _), p in zip(G, segs)])
    else:
        N, big = one(q["pts"], q.get("nodes"), loop)
        if N: q["kick"] = dict(nodes=N)
    return big


def of_kick(out, curve, part, K, outline):
    """記録 K（点と mm）に合わせて、外形線と断面に角を立てた形を添える。→ 画面に返す表。"""
    if not K or not len(K["at"]): return dict(mm=K["mm"] if K else .2, at=[], big=0)
    at = np.asarray(K["at"], float); big = max([kick(q, curve, part, at, K["mm"]) for q in out if q["layer"] == "断面" and q["fill"] and not q.get("made") or outline(q)], default=0.0)
    return dict(mm=K["mm"], at=np.round(at, 2).tolist(), big=round(big, 2))
