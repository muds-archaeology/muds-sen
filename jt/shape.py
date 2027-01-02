"""なぞった線から、形の比較に使う閉じた輪郭を作る。器全体（whole）と断面だけ（section）。
CSV は mm で y が下向き、TPS は画素で左下が原点。始点はいちばん上、左回り、等間隔 N 点。"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ND

from . import contour as CT
from . import drawing as D
from . import store
from . import trace_case as T

N, IMG, REACH, NEAR = 200, .1, 6.0, 1.5      # 点の数・TPS の画像の 1 画素（mm）・口縁の横線を断面まで延ばす限り（mm）・端を結ぶすきまの限り（mm）
PARTS = {"whole": "器全体", "section": "断面だけ"}


def strokes(case):
    c, b = D.load(case); A = c["axes"][c["current"]]
    if b["provisional"]: raise ValueError("中軸線と縮尺を合わせていません")
    S = {i: s for i, s in D.replay(store.read(case / "state.json")).items()}; S = CT.add(S, A); L = [(s, np.array(T.to_mm(A, s["px"]), float)) for s in S.values()]
    if any(s.get("by") == "draft" for s, _ in L): raise ValueError("確かめていない下書きの線が残っています")
    return c, [(s, p) for s, p in L if s["kind"] in ("outline", "section")]


def even(P):
    """閉じた線を、向きと始点をそろえて等間隔の N 点にする。P は y 上向き。"""
    P = np.asarray(P, float); P = P[:-1] if np.hypot(*(P[0] - P[-1])) < 1e-9 else P; x, y = P.T
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0: P = P[::-1]      # 左回り
    P = np.roll(P, -int(np.lexsort((P[:, 0], -P[:, 1]))[0]), 0); Q = np.vstack([P, P[:1]]); l = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]; t = np.linspace(0, l[-1], N, endpoint=False)
    return np.stack([np.interp(t, l, Q[:, i]) for i in (0, 1)], 1)


def section(L):
    M = [p for s, p in L if s["kind"] == "section" and not s.get("sec")]
    if not M: raise ValueError("断面がありません")
    if len(M) > 1: raise ValueError("断面が %d つあります。使う 1 つだけを残してください" % len(M))
    P = M[0]; g = float(np.hypot(*(P[0] - P[-1])))
    if g > .5: raise ValueError("断面が閉じていません（すきま %.1f mm）" % g)
    return P, g


def trace(M):
    """塗った形の外周（画素の角を通る線）。"""
    M = np.pad(M, 1); nxt = {}
    for dy, dx, a, b in ((-1, 0, (0, 0), (0, 1)), (0, 1, (0, 1), (1, 1)), (1, 0, (1, 1), (1, 0)), (0, -1, (1, 0), (0, 0))):
        for y, x in zip(*np.nonzero(M & ~np.roll(M, (-dy, -dx), (0, 1)))): nxt.setdefault((y + a[0], x + a[1]), []).append((y + b[0], x + b[1]))
    best = []
    while nxt:
        p0 = p = next(iter(nxt)); R = [p]
        while True:
            q = nxt[p].pop(); nxt[p] or nxt.pop(p); p = q; R.append(p)
            if p == p0: break
        if len(R) > len(best): best = R
    return np.array(best, float)[:, ::-1] - 1


def whole(L):
    """左は外形線、右は断面の外側。描かれたまま、外から塗って残った所を器の形とする（くぼみは外に残る）。線の端どうしのすきまは 1.5 mm まで結ぶ。"""
    if not L: raise ValueError("外形線と断面がありません")
    X = np.vstack([p for _, p in L]); PX = max(.05, float(np.ptp(X, 0).max()) / 4000); lo = X.min(0) - 2; size = np.ceil((X.max(0) + 2 - lo) / PX).astype(int); I = Image.new("1", tuple(size)); d = ImageDraw.Draw(I); q = lambda p: [tuple(v) for v in (p - lo) / PX]
    sec = Image.new("1", tuple(size)); [ImageDraw.Draw(sec).polygon(q(p), fill=1, outline=1) for s, p in L if s["kind"] == "section"]
    for s, p in L: d.polygon(q(p), fill=1, outline=1) if s["kind"] == "section" else d.line(q(p), fill=1)
    E = [e for _, p in L for e in (p[0], p[-1])]; gaps = []
    for e in E:      # 端から、ほかの線のいちばん近い所へ
        B = [(float(h.min()), p[h.argmin()]) for _, p in L if not (np.allclose(p[0], e) or np.allclose(p[-1], e)) for h in [np.hypot(*(p - e).T)]]
        if B and .03 < min(B, key=lambda v: v[0])[0] < NEAR: g, t = min(B, key=lambda v: v[0]); d.line(q(np.array([e, t])), fill=1); gaps.append(g)
    for s, p in L:      # 口縁の横線は、断面の手前で止めて描かれることがある。その向きのまま、断面に当たるまで延ばす
        if s["kind"] != "outline" or np.ptp(p[:, 1]) > .05 * np.ptp(p[:, 0]) + .3: continue
        e, f = sorted((p[0], p[-1]), key=lambda v: -v[0])
        if e[0] <= 0: continue
        u = (e - f) / max(np.hypot(*(e - f)), 1e-9); r = np.arange(0, REACH, PX / 2); Y = np.round((e + r[:, None] * u - lo) / PX).astype(int); on = [bool(sec.getpixel(tuple(v))) if 0 <= v[0] < size[0] and 0 <= v[1] < size[1] else False for v in Y.tolist()]
        if any(on) and on.index(True) > 0: g = float(r[on.index(True)]); d.line(q(np.array([e, e + (g + PX) * u])), fill=1); gaps.append(g)
        if not any(on):      # 断面の先が少し上か下にあって当たらないときは、NEAR までのずれなら、高さのいちばん近い所（断面の先）へ結ぶ
            C = [(float(abs(p_[i, 1] - e[1])), float(p_[i, 0] - e[0]), p_[i]) for s_, p_ in L if s_["kind"] == "section" for i in np.nonzero((np.abs(p_[:, 1] - e[1]) < NEAR) & (p_[:, 0] > e[0]) & (p_[:, 0] < e[0] + REACH))[0]]
            if C: _, g, t = min(C, key=lambda v: v[:2]); d.line(q(np.array([e, t])), fill=1); gaps.append(g)
    W = np.array(I); lab, _ = ND.label(~W); body = lab != lab[0, 0]; lab, n = ND.label(body); M = lab == 1 + np.argmax(ND.sum(body, lab, range(1, n + 1)))
    R = X.max(0) - X.min(0)
    if M.sum() * PX * PX < .25 * R[0] * R[1]: raise ValueError("外形が閉じていません。口縁・外形線・断面の端がつながっているか見てください")
    P = trace(M) * PX + lo; K = np.ones(9) / 9; P = P[:-1]; P = np.stack([ND.convolve1d(P[:, i], K, mode="wrap") for i in (0, 1)], 1)      # 画素の段をならす
    return P, max(gaps, default=0.)


def one(case, part):
    """1 点ぶん。作れないときは、わけを返す。"""
    r = dict(id=case.name, P=None, why="", gap=0., lines=[], mirrored=False, site="")
    try:
        c, L = strokes(case); r.update(lines=[p for _, p in L], mirrored=any(s.get("by") == "mirror" for s, _ in L), site=str(c.get("info", {}).get("coverage") or "").strip()); r["P"], r["gap"] = (whole if part == "whole" else section)(L)
    except ValueError as e: r["why"] = str(e)
    return r


def write(to, part, rows):
    for n in ("outlines", "tps"): (to / n).mkdir(parents=True)
    tps, meta, no = [], [], 0
    for r in rows:
        ok = r["P"] is not None; name = ""
        if ok:
            Q = even(r["P"]); X = np.vstack([r["P"], *r["lines"]]); lo, hi = X.min(0) - 5, X.max(0) + 5; C = np.stack([Q[:, 0] - lo[0], hi[1] - Q[:, 1]], 1); w, h = np.ceil((hi - lo) / IMG).astype(int).tolist()
            name = (r["id"] if r["id"].isascii() else "no%03d" % (no + 1)) + ".png"      # 日本語の名前を読めないソフトがあるので、画像は番号にする
            with open(to / "outlines" / (r["id"] + ".csv"), "x", newline="", encoding="utf-8") as f: o = csv.writer(f); o.writerow(["x", "y"]); o.writerows(np.round(C, 4).tolist())
            I = Image.new("L", (w, h), 255); d = ImageDraw.Draw(I); [d.line([((x - lo[0]) / IMG, (hi[1] - y) / IMG) for x, y in p], fill=0, width=3) for p in r["lines"]]; I.save(to / "tps" / name, dpi=(25.4 / IMG, 25.4 / IMG))
            tps += ["LM=0", "OUTLINES=1", "POINTS=%d" % N, *["%.3f %.3f" % (x / IMG, h - y / IMG) for x, y in C], "IMAGE=" + name, "SCALE=%.6f" % IMG, "COMMENT=" + name[:-4], "ID=%d" % no]; no += 1
        meta.append(dict(item_id=r["id"], site=r["site"] or "未記入", outline_ok=ok, n_points=N if ok else 0, mm_per_px="1.000000", source="trace", part=part, mirrored=r["mirrored"], gap_mm="%.2f" % r["gap"], tps_image=name, note=r["why"]))
    (to / "tps" / "outlines.tps").write_bytes("\r\n".join(tps + [""]).encode())
    with open(to / "meta.csv", "x", newline="", encoding="utf-8") as f: o = csv.DictWriter(f, list(meta[0])); o.writeheader(); o.writerows(meta)


def export(cases, parts, to):
    """新しいフォルダ（outline_日時）に書く。1 つも作れないときは、何も作らない。"""
    parts = [p for p in PARTS if p in parts]
    if not parts: raise ValueError("器全体か断面だけを選んでください")
    R = {p: [one(c, p) for c in cases] for p in parts}; skip = [dict(id=r["id"], part=PARTS[p], why=r["why"]) for p in parts for r in R[p] if r["P"] is None]
    if not any(r["P"] is not None for v in R.values() for r in v): raise ValueError("輪郭を作れませんでした：" + "／".join(dict.fromkeys(s["id"] + "：" + s["why"] for s in skip[:3])))
    base = to / time.strftime("outline_%Y%m%d-%H%M%S"); out = base; n = 1
    while out.exists(): n += 1; out = base.with_name(f"{base.name}_{n}")
    for p in parts: write(out / p, p, R[p])
    return dict(dir=str(out), made={PARTS[p]: sum(r["P"] is not None for r in R[p]) for p in parts}, skip=skip)
