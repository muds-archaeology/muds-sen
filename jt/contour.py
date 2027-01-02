"""断面の縁を、ふつうの線として扱う。

断面をなぞった 1 周の線は、初めて分けたとき、ふつうの外形線（印 sec＝もとの断面の番号）に置き換わる。
そのあとは、ほかの線と同じように、分ける・まとめる・動かす・消す・線種を替えることができる。
塗りは、縁の線を端から端へたどった形で、そのつど作る（記録には残さない）。線を消した所は、まっすぐにつないで塗る。"""
from __future__ import annotations

import numpy as np

from . import lines as LN
from . import trace_case as T
from . import turns as TN

NEAR = 1.0        # 端どうしがこれより近ければ、つながっているとみなす（mm）


def _closed(P): return P if np.hypot(*(P[0] - P[-1])) < 1e-3 else np.vstack([P, P[:1]])


def chain(L):
    """線の並び（mm）を、近い端どうしでたどって 1 周の形にする。→ (形, つなぎの合計の長さ)"""
    L = [np.asarray(p, float) for p in L]; out = [L.pop(0)]; gap = 0.0
    while L:
        e = out[-1][-1]; d, i, r = min((float(np.hypot(*(p[j] - e))), i, j) for i, p in enumerate(L) for j in (0, -1)); q = L.pop(i); gap += d; out.append(q if r == 0 else q[::-1])
    X = np.vstack(out); return X, gap + float(np.hypot(*(X[0] - X[-1])))


def add(S, A):
    """縁の線から、断面（塗り）を作って S に足す。断面を見る計算（横線の止まる所など）は、これまでどおり断面として使える。"""
    G = {}; mm = lambda s: T.to_mm(A, s["px"])
    for s in S.values():
        if s.get("sec") and s["sec"] not in S: G.setdefault(s["sec"], []).append(s)
    for g, M in G.items():
        L = [mm(s) for s in M]; ends = lambda: [p[j] for p in L for j in (0, -1)]
        for s in S.values():      # 空いた所をつなぐように引かれた線も、縁に入れる
            if s.get("sec") or s["kind"] not in ("line", "thin", "bold", "dash", "unit"): continue
            p = mm(s); E = ends(); near = [sum(np.hypot(*(e - q)) < NEAR for e in E) for q in (p[0], p[-1])]
            if near == [1, 1] and np.hypot(*(p[0] - p[-1])) > NEAR: L.append(p)
        X, gap = chain(L); l = float(np.hypot(*np.diff(X, axis=0).T).sum())
        if len(X) < 4 or gap > .5 * l: continue      # ほとんど消した縁は、塗らない
        S[g] = dict(id=g, kind="section", side="i", ver=M[0]["ver"], px=T.to_px(A, _closed(X)).tolist(), made=True)
    return S


def _nodes(A, s): return np.reshape(T.to_mm(A, np.reshape(s["npx"], (-1, 2))), (-1, 6)) if s.get("npx") else None


def _ring(A, s):
    """断面の 1 周の線。→ (点, 節)。始めと終わりは同じ点。"""
    N = _nodes(A, s); P = _closed(T.to_mm(A, s["px"]))
    if N is None: return P, None
    N = N.copy()
    if np.hypot(*(N[0, :2] - N[-1, :2])) > 1e-3: N = np.vstack([N, N[:1]])
    N[0, 2:4] = N[0, :2]; N[-1, 4:] = N[-1, :2]; return np.array(LN.D.curve(N)[0]), N


def _span(P, N, a, b, l):
    """1 周の線の、a から b まで（b が a より手前なら、始めをまたぐ）。"""
    if b > a + 1e-6: return LN.part(P, N, a, b)
    if l - a < .02: return LN.part(P, N, 0, b)
    if b < .02: return LN.part(P, N, a, l)
    p, n = LN.part(P, N, a, l); q, m = LN.part(P, N, 0, b)
    if n is not None: n = np.array(n); m = np.array(m); n[-1, 4:] = m[0, 4:]; n = np.vstack([n, m[1:]])
    return np.vstack([p, q[1:]]), n


def _arc(P, l, e):
    """破損面の線の両端が縁に乗っていれば、替わる側の (始め, 終わり)。乗っていなければ None。"""
    F = [LN.foot(P, q) for q in e]; u = LN.length(P)
    if max(np.hypot(*(np.array([np.interp(f, u, P[:, i]) for i in (0, 1)]) - q)) for f, q in zip(F, e)) > NEAR: return None
    a, b = F; w = (b - a) % l; a, b, w = (a, b, w) if w <= l / 2 else (b, a, l - w); return (a, b) if w <= 2.5 * np.hypot(*(np.asarray(e[0]) - e[1])) + 3 else None


def split(S, A, s, at):
    """1 周の断面 s を、点 at で分け、ふつうの線にする。→ ([(点, 節)], 縁に入れる破損面の線の番号)
    縁は 1 周つながっているので、分かれ目が 1 つだけのときは、いちばん強く折れる所でも分ける。すでに引いてある破損面の所は、その線が縁になる。"""
    P, N = _ring(A, s); l = float(LN.length(P)[-1]); cut, gone, arcs = [], [], []
    for q in S.values():
        if q.get("pen") == "broken":
            r = _arc(P, l, T.to_mm(A, q["px"])[[0, -1]])
            if r and not any((r[0] - g[0]) % l < (g[1] - g[0]) % l - .05 or (g[0] - r[0]) % l < (r[1] - r[0]) % l - .05 for g in gone): gone.append(r); cut += r; arcs.append(q["id"])
    for q in at:
        f = LN.foot(P, q)
        if not any((f - a) % l < (b - a) % l for a, b in gone): cut.append(f)
    far = lambda a, b: min((a - b) % l, (b - a) % l); C = []
    for f in cut: C += [f] if all(far(f, c) > .3 for c in C) else []
    if len(C) == 1:
        K = [(t[2], LN.foot(P, t[:2])) for t in TN.find(P, True)]; K = [k for k in K if far(k[1], C[0]) > 3]; C.append(max(K)[1] if K else (C[0] + l / 2) % l)
    C.sort(); out = []
    for a, b in zip(C, [*C[1:], C[0]]):
        m = (a + ((b - a) % l) / 2) % l
        if not any((m - x) % l < (y - x) % l for x, y in gone): out.append(_span(P, N, a, b, l))
    return out, arcs


def swap(S, A, g, ends):
    """縁の線（断面 g）の 2 点 ends の間を、破損面に替える。→ (縁から外す線の番号, 分けて作る線 [(もとの線, 点, 節)])。替えられなければ None。"""
    X = _closed(T.to_mm(A, S[g]["px"])); l = float(LN.length(X)[-1]); r = _arc(X, l, ends)
    if r is None: return None
    a, b = r; w = (b - a) % l; inside = lambda q: (LN.foot(X, q) - a) % l < w; gone, made = [], []
    for s in [s for s in S.values() if s.get("sec") == g]:
        N = _nodes(A, s); P = T.to_mm(A, s["px"]) if N is None else np.array(LN.D.curve(N)[0]); u = LN.length(P); C = [0.0]
        for q in ends:
            f = LN.foot(P, q)
            if .05 < f < u[-1] - .05 and np.hypot(*(np.array([np.interp(f, u, P[:, i]) for i in (0, 1)]) - q)) < NEAR: C.append(float(f))
        C = sorted([*C, float(u[-1])]); W = [(x, y) for x, y in zip(C, C[1:]) if y - x > .02]; keep = [(x, y) for x, y in W if not inside([np.interp((x + y) / 2, u, P[:, i]) for i in (0, 1)])]
        if len(keep) == len(W) == 1: continue
        gone.append(s["id"]); made += [(s, *LN.part(P, N, x, y)) for x, y in keep]
    return gone, made
