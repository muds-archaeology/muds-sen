"""横線の届く長さ、斜めの線を引くときに寄せる相手、断面から写す外形。"""
from __future__ import annotations

import numpy as np

from . import sketch
from . import trace_case as T
from .geom import crossings


def _shapes(A, S):
    """なぞった外形線と断面（mm）。断面は閉じた輪にする。"""
    O, C = [], []
    for s in S.values():
        if s["kind"] == "outline": O.append(T.to_mm(A, s["px"]))
        if s["kind"] == "section": P = T.to_mm(A, s["px"]); C.append(np.vstack([P, P[:1]]))
    return O, C


def _across(L, z): return [float(v) for P in L for v in crossings(P, z)]


def reach(A, S, side, z, gap):
    """高さ z の横線。左は外形線まで、右は断面の内側の gap だけ手前まで。戻り値＝(高さ, 端の x)。引けなければ None。"""
    O, C = _shapes(A, S); first, second = (O, C) if side == "o" else (C, O); E = next((v for v in (first, second) if v), None)
    if E is None: return None
    top, low = max(P[:, 1].max() for P in E) - 1e-3, min(P[:, 1].min() for P in E) + 1e-3
    if not low <= z <= top: n = top if z > top else low; z = n if abs(n - z) <= 1.5 else z      # 上端・下端のすぐ外を押したときは、端の高さにそろえる
    g = -1 if side == "o" else 1; x = [v * g for v in _across(first, z)]
    if side == "i" and C: t, b = max(P[:, 1].max() for P in C), min(P[:, 1].min() for P in C); h = min(max(z, b + .6), t - .6); x += _across(C, h) if h != z else []      # 口縁の高さでは、少し内側の高さで断面の手前を決める
    x = [v for v in x if v > .5] or [abs(v) for v in _across(second, z) if abs(v) > .5]
    if not x: return None
    e = max(x) if side == "o" else min(x) - gap; return (float(z), float(g * e)) if e > 1 else None


def edge(A, S, gap):
    """斜めの線を引くときに寄せる相手。o＝左の外形線、r＝右の断面の外側、i＝右の断面の内側（横線と同じだけ手前）。"""
    O, C = _shapes(A, S); out = dict(o=[], r=[], i=[]); L = [P for P in O if np.ptp(P[:, 1]) > 3 and P[:, 0].max() < 1]
    if L: P = max(L, key=lambda P: np.ptp(P[:, 1])); out["o"] = np.round(P, 2).tolist()
    if C:
        P = max(C, key=lambda P: np.ptp(P[:, 1]))
        for z in np.arange(P[:, 1].min() + .05, P[:, 1].max(), .3):
            x = [v for v in crossings(P, z) if v > 0]
            if x: out["r"].append([round(float(max(x)), 2), round(float(z), 2)]); out["i"].append([round(float(min(x) - gap), 2), round(float(z), 2)])
    return out


def outer(P):
    """断面の輪郭 → 外側の線（口縁・裾の端から、中軸線の側の端まで）。"""
    P = np.asarray(P, float); P = P[:-1] if np.hypot(*(P[0] - P[-1])) < .05 else P; P = P * [np.sign(P[:, 0].mean()) or 1, 1]; x0 = P[:, 0].min(); near = P[:, 0] < x0 + .3; za = P[near, 1].mean(); rim = int(P[:, 1].argmax() if P[:, 1].max() - za >= za - P[:, 1].min() else P[:, 1].argmin())
    Q = np.roll(P, -rim, axis=0); n = np.flatnonzero(Q[:, 0] < x0 + .3); a, b = Q[:n[0] + 1], np.vstack([Q[:1], Q[:n[-1] - 1:-1]]); span = lambda R: R[np.argsort(R[:, 1])]
    z = np.linspace(max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max()), 11)[1:-1]; far = [max(crossings(a, v), default=0) - max(crossings(b, v), default=0) for v in z]; return a if np.sum(np.sign(far)) >= 0 else b


def unbroken(P, B):
    """外側の線（口縁・裾の側から）を、割れた端の手前で止める。B＝破損面の線。無ければ、中軸線の側の 3 mm で、はじめに強く折れる所。"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = len(P) - 1
    near = [i for i in range(len(P)) if l[i] > .5 * l[-1] and any(np.linalg.norm(Q - P[i], axis=1).min() < .3 for Q in B)]
    if near: return P[:near[0] + 1]
    if P[:, 0].min() < 1: return P      # 中軸線まで続く断面
    s = np.arange(0, l[-1], .1); X = np.c_[np.interp(s, l, P[:, 0]), np.interp(s, l, P[:, 1])]; w = 8
    for i in range(w, len(X) - w):
        a, b = X[i] - X[i - w], X[i + w] - X[i]; g = abs(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))
        if X[i, 0] < P[:, 0].min() + 3 and s[i] > .5 * l[-1] and g > 40:
            j = i + int(np.argmax([abs(np.degrees(np.arctan2(*(lambda a, b: (a[0] * b[1] - a[1] * b[0], a @ b))(X[m] - X[m - w], X[m + w] - X[m])))) for m in range(i, min(i + w, len(X) - w))])); return np.vstack([P[l < s[j]], X[j]])
    return P


def mirror(A, S):
    """反転復元。断面の外側の線を、中軸線の反対側へ同じ形で写した外形線の節と、口縁（裾）の横線を左の外形線まで延ばしたもの。割れた端は写さない。
    戻り値＝(外形線の節, 横線の節, 置き換える横線の番号か None)。"""
    C = [T.to_mm(A, s["px"]) for s in S.values() if s["kind"] == "section"]
    if not C: raise ValueError("先に、断面をなぞってください")
    P = unbroken(outer(max(C, key=lambda P: np.ptp(P[:, 1]))), [T.to_mm(A, s["px"]) for s in S.values() if s.get("pen") == "broken"]) * [-1, 1]; x, z = P[0]; old, a = None, [0.0, float(z)]
    for i, s in S.items():      # 左側に引いてある口縁の横線
        if s["kind"] not in ("outline", "line") or not s.get("px"): continue
        Q = T.to_mm(A, s["px"])
        if np.ptp(Q[:, 1]) < 1 and abs(Q[:, 1].mean() - z) < 1.5 and x - 1 < Q[:, 0].min() < -1 and Q[:, 0].max() > -2: old = i; a = Q[Q[:, 0].argmax()].tolist(); break
    return sketch.shape(P, .1)[0], [[*a] * 3, [float(x), float(a[1])] * 3], old
