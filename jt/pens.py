"""線種の表。用途ごとに、種類（実線・破線・鎖線）と太さ（掲載時 mm）を登録しておく。

表は資料（case.json の pens）が持つ。引いた線は線種の番号を持ち、表を直すと、その線種で引いた線がまとめて変わる。
表に名前を付けたもの（仕様）は、資料の置き場の「線種の仕様.json」に入れて、どの資料からも使う。
"""
from __future__ import annotations

import time

import numpy as np

from . import store

KINDS = ("line", "dash", "unit")
FIX = ("outline", "section", "axis", "hsolid", "hcut", "faint", "grain", "broken")      # アプリが使い道を決めている線種。消せない・名前と種類は変えない
ONLY = ("section", "axis", "faint", "grain")       # 「線」の道具では選べないもの
D0 = dict(dash=(.9, .5), unit=(1.4, .4))     # 破線・鎖線の、長さと間（掲載時 mm）
FAINT_W = .09
FIRST = [dict(id=i, name=n, kind=k, w=w, **(dict(d=list(D0[k])) if k in D0 else {})) for i, n, k, w in (
    ("outline", "外形線", "line", .10), ("hcut", "ロクロ目（切れる横線）", "line", .06), ("hsolid", "稜・段（通す横線）", "line", .06), ("section", "断面の輪郭", "line", .06), ("axis", "中軸線", "line", .05),
    ("faint", "かすれ線（最大）", "line", FAINT_W), ("grain", "砂粒（太い端）", "line", .15), ("broken", "破損面", "line", .06),
    ("pa", "ハケ目・カキ目", "line", .04), ("pb", "ヘラ記号・境の線", "line", .06), ("pc", "ミガキ・暗文", "line", .10), ("pd", "指頭圧痕・復元", "dash", .06), ("pe", "ケズリの単位・継ぎ目", "unit", .06), ("pf", "透かしの縁", "line", .06))]     # 太さと用途は仮の値


def full(L): return L + [p for p in FIRST if p["id"] == "broken" and "broken" not in {q.get("id") for q in L}]      # 前の表には「破損面」が無い


def table(c): return full(c.get("pens") or FIRST)


def within(R, P):
    """点 P が、多角形 R の中にあるか。"""
    x, z = np.asarray(P, float).T; a, b = R, np.roll(R, -1, axis=0); up = (a[:, 1] > z[:, None]) != (b[:, 1] > z[:, None]); dz = b[:, 1] - a[:, 1]
    return (up & (x[:, None] < a[:, 0] + (z[:, None] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(dz == 0, 1, dz))).sum(1) % 2 == 1


def room(polys, a, z):
    """破損面の両端 a・z が縁に乗っている断面から、a〜z の間の縁をまっすぐに替えた形を返す（弧が収まるべき範囲）。無ければ None。"""
    for P in polys:
        P = np.asarray(P, float)[:, :2]; P = P[:-1] if np.hypot(*(P[0] - P[-1])) < 1e-6 else P; i, k = (int(np.hypot(*(P - e).T).argmin()) for e in (a, z))
        if len(P) < 4 or i == k or max(np.hypot(*(P[i] - a)), np.hypot(*(P[k] - z))) > 1: continue
        L = lambda Q: float(np.hypot(*np.diff(Q, axis=0).T).sum()); n = len(P); G = [P[np.arange(s, s + (e - s) % n + 1) % n] for s, e in ((i, k), (k, i))]; g = int(L(G[0]) < L(G[1])); keep = G[g]; s, e = (a, z) if g == 0 else (z, a)
        return np.vstack([[s], keep[1:-1], [e]])
    return None


def fitted(P, u, m, h, R):
    """弧の両端の立ち上がりを、断面の角の開きに合わせて寝かせ、断面 R の外へ出ないようにする。P＝弧の継ぎ目、u・m＝弦の向きとふくらむ向き、h＝弧の幅。"""
    D_ = R[1:-1] if len(R) > 3 else R; t = np.linspace(0, 1, 42)[1:-1, None]; A = (90, 80, 70, 60, 50, 42, 34, 27, 20, 14, 8, 4); N = [[*p] * 3 for p in P]; lim = []
    for p, w, far in ((P[0], u, P[-1]), (P[-1], -u, P[0])):      # 両端：弦と、断面の縁との開き。縁の線に重ならないように、その 7 割までにする
        end = R if np.hypot(*(R[0] - p)) < np.hypot(*(R[-1] - p)) else R[::-1]; l = np.hypot(*(end - p).T); q = end[1:][int(np.argmax(l[1:] > 1.5))] - p if (l[1:] > 1.5).any() else m; lim.append(.7 * float(np.degrees(np.arctan2(q @ m, q @ w))) if q @ m > 0 else 4.0 if q @ w > 0 else 90.0)
    for i in range(len(P) - 1):
        p, q = P[i], P[i + 1]; best = None
        for s, e in sorted(((s, e) for s in A for e in A), key=lambda v: (-min(v) - .5 * max(v), abs(v[0] - v[1]))):
            if i == 0 and s > max(lim[0], 4) or i == len(P) - 2 and e > max(lim[1], 4): continue
            g = lambda w, d: h * .5 * (np.cos(np.radians(d)) * w + np.sin(np.radians(d)) * m); c0, c1 = p + g(u, s), q + g(-u, e); X = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * c0 + 3 * t * t * (1 - t) * c1 + t ** 3 * q
            if within(R, X).all(): best = (c0, c1); break
        if best is None: best = (p + u * h / 3, q - u * h / 3)
        N[i][4:6], N[i + 1][2:4] = best
    return N


def broken(a, z, form="arc", n=0, flip=False, body=None, R=None):
    """破損面（割れた端）の線。a から z まで、同じ大きさの弧（arc）かぎざぎざ（zig）を n 個連ねる。ふくらむのは器の側（body＝器の側の点）。n が 0 なら長さで決める。R＝弧が収まるべき断面の形（room）。"""
    a, z = np.array(a, float), np.array(z, float); v = z - a; l = float(np.hypot(*v)); n = int(n) or (2 if l < 12 else 3); n = min(max(n, 1), 12); u = v / (l or 1); m = np.array([-u[1], u[0]])
    if R is not None: body = (a + z) / 2 + m * (.05 if within(R, [(a + z) / 2 + m * .05])[0] else -.05)
    if body is not None and (np.asarray(body, float) - (a + z) / 2) @ m < 0: m = -m
    m = -m if flip else m; h = l / n; N = []
    if form == "zig":
        for i in range(n): N += [[*(a + u * h * i)] * 3, [*(a + u * h * (i + .5) + m * h * .6)] * 3]
        return [[round(float(x), 3) for x in q] for q in N + [[*z] * 3]]
    d = m * h * .5; P = [a + u * h * i for i in range(n + 1)]      # 深さは弧の幅の 0.38 倍
    if R is not None and not flip: return [[round(float(x), 3) for x in n] for n in fitted(P, u, m, h, R)]
    return [[round(float(x), 3) for x in (*p, *(p + d if i else p), *(p + d if i < n else p))] for i, p in enumerate(P)]


def clean(L):
    """画面から来た表を確かめて、残す形にする。"""
    if not isinstance(L, list) or len(L) > 60: raise ValueError("線種の表の形が違います")
    L = full(L)
    F = {p["id"]: p for p in FIRST}; out, seen = [], set()
    for i, p in enumerate(L):
        q = str(p.get("id") or "p%d" % (time.time_ns() + i))[:40]; fix = q in FIX; name = F[q]["name"] if fix else str(p.get("name", "")).strip()[:40]; kind = F[q]["kind"] if fix else p.get("kind")
        if q in seen or kind not in KINDS: raise ValueError("線種の表の形が違います")
        if not name: raise ValueError("線種の名前を入れてください")
        w = float(p["w"])
        if not .01 <= w <= 2: raise ValueError("「%s」の太さは 0.01〜2 mm で入れてください" % name)
        s = dict(id=q, name=name, kind=kind, w=round(w, 3))
        if kind in D0:
            s["d"] = [round(float(v), 2) for v in (p.get("d") or D0[kind])][:2]
            if len(s["d"]) != 2 or not all(.05 <= v <= 20 for v in s["d"]): raise ValueError("「%s」の長さと間は 0.05〜20 mm で入れてください" % name)
        seen.add(q); out.append(s)
    if len({p["name"] for p in out}) != len(out): raise ValueError("同じ名前の線種があります")
    if set(FIX) - seen: raise ValueError("外形線・横線などの決まった線種は消せません")
    return out


def dash(p): return None if p["kind"] == "line" else tuple(p["d"]) if p["kind"] == "dash" else (*p["d"], .2, p["d"][1])


def dress(T, s):
    """線に、表の今の太さと種類を着せる。線種の番号の無い古い線は、引いたときの太さのまま。"""
    p = T.get(s.get("pen") or (s["kind"] if s["kind"] in FIX else None))
    if p is None: return s
    if s["kind"] in ("faint", "grain", "outline", "section"): return dict(s, pw=p["w"])
    return dict(s, kind=p["kind"], pw=p["w"], dd=dash(p), label=p["name"])


def merge(old, new, used):
    """仕様を当てる。同じ名前の線種は番号を引き継ぎ、仕様に無くても使っている線種は残す。"""
    ids, names = {p["id"] for p in old}, {p["name"]: p["id"] for p in old}; have = {p["id"] for p in new}; out = [dict(p, id=p["id"] if p["id"] in ids else names[p["name"]] if p["name"] in names and names[p["name"]] not in have else p["id"]) for p in new]
    got = {p["id"] for p in out}; name = {p["name"] for p in out}
    for p in old:
        if p["id"] in used and p["id"] not in got: out.append(dict(p, name=p["name"] if p["name"] not in name else (p["name"] + "（前の表）")[:40]))
    return clean(out)


def specs(root):
    p = root / "線種の仕様.json"; return store.read(p, dict(specs={}, first=None))
