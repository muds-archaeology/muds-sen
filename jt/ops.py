"""資料への操作。1 回の操作を 1 つの記録として積む。元に戻す・やり直すは、積んだ記録の位置を動かすだけ。

保存：state.json（操作の並び）と log.jsonl（取り消した操作も含む全記録・追記だけ）。
"""
from __future__ import annotations

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

from . import draft, geom
from . import contour as CT
from . import drawing as D
from . import fill as FL
from . import level as LV
from . import lines as LN
from . import pens as Q
from . import record as R
from . import sketch
from . import store
from . import trace_case as T

COMMON = ("creator", "publisher", "coverage", "rights")      # ほかの資料から写す、共通の欄だけ（資料ごとに違うものは写さない）


def case_dir(root, name):
    p = {q.name: q for q in root.iterdir() if (q / "case.json").exists()}.get(name)
    if p is None: raise ValueError("資料が見つかりません")
    return p


write = store.write
def read(case): return store.read(case / "state.json", dict(ops=[], n=0))


def save(case, st, what):
    write(case / "state.json", st)
    def put():
        with open(case / "log.jsonl", "a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **what), ensure_ascii=False) + "\n")
    store.again(put)


def status(p):
    """資料の一覧に出す、進み具合。"""
    try: c, st = store.read(p / "case.json"), read(p); lines = len(D.replay(st))
    except Exception: return dict(id=p.name, at=0, lines=0, info=0, done=False, out="no", bad=True)      # 1 つ読めなくても、ほかの資料は出す
    X = [q.stat().st_mtime for q in (p / "export").glob("*.svg") if "_実寸に戻した_" not in q.name]; f = p / "state.json"
    return dict(id=p.name, at=(f if f.exists() else p / "case.json").stat().st_mtime, lines=lines, info=len(c.get("info", {})), done=bool(c.get("done")), out=("no" if not X else "old" if f.exists() and f.stat().st_mtime > max(X) else "yes"))


def look_of(kind, pw):
    """線の道具の種類と太さ → 記録に残す種類。実線は、太さで細線・線・太線に分ける。"""
    pw = min(D.WEIGHTS, key=lambda v: abs(v - float(pw)))
    if kind not in ("line", "dash", "unit"): raise ValueError("線の種類が違います")
    return dict(kind={.04: "thin", .10: "bold"}.get(pw, "line") if kind == "line" else kind, pw=pw)

def pen_of(c, i):
    """登録した線種 → 記録に残す種類・太さ・番号。"""
    p = {p["id"]: p for p in Q.table(c) if p["id"] not in Q.ONLY}.get(i)
    if p is None: raise ValueError("その線種は登録されていません")
    return dict(kind=p["kind"], pw=p["w"], pen=p["id"])


def used(st): return {s.get("pen") for s in D.replay(st).values()} - {None}


def spec_file(root, j):
    """線種の表に名前を付けた「仕様」の出し入れ。同じ名前で直したとき・消したときは、前のものを past に残す。"""
    F = Q.specs(root); name = str(j["name"]).strip()[:40]; k = j["do"]
    if not name: raise ValueError("仕様の名前を入れてください")
    if k in ("save", "del") and name in F["specs"]: F.setdefault("past", []).append(dict(name=name, until=time.strftime("%Y-%m-%d %H:%M:%S"), pens=F["specs"][name]))
    if k == "save": F["specs"][name] = Q.clean(j["pens"])
    elif name not in F["specs"]: raise ValueError("その仕様はありません")
    elif k == "del": del F["specs"][name]; F["first"] = None if F["first"] == name else F["first"]
    elif k == "first": F["first"] = name if j["on"] else None      # 新しい資料で、はじめに使う仕様
    else: raise ValueError("知らない操作です")
    write(root / "線種の仕様.json", F); return F

def begin(root, case):
    """まだ何も描いていない資料を開いたとき、「はじめに使う仕様」があれば写す。"""
    F = Q.specs(root); c = store.read(case / "case.json"); st = read(case)
    if F["first"] and "pens" not in c and not st["ops"]: c["pens"] = F["specs"][F["first"]]; c["spec"] = F["first"]; write(case / "case.json", c); save(case, st, dict(op="spec", name=F["first"], pens=c["pens"]))


def over_of(j): return "none" if j.get("over") == "none" else "side"
def fade_of(j): return {"fade": round(min(max(float(j["fade"]), 0), 100))} if j.get("fade") is not None else {}      # かすれ度。無ければもとの形（50）
def grain_form(j): return dict(form="comet" if j.get("form") == "comet" else "solid", **({"gw": round(min(max(float(j["gw"]), .05), 5), 2)} if j.get("gw") is not None else {}))      # 砂粒の印の形と、末端の太さ（掲載時 mm）
def seed_of(N): return "c%d" % zlib.crc32(json.dumps(N).encode())      # かすれの乱数の種。候補の見本と、採った後の線を同じ形にする
def gap_of(j): return round(min(max(float(j.get("gap", .4)), 0), 10), 2)


def brk_of(q): return dict(form="zig" if q.get("form") == "zig" else "arc", n=min(max(int(q.get("n") or 0), 0), 12), flip=bool(q.get("flip")))


def edges(case, st): return [q["pts"] for q in D.compose(case, st)["items"] if q["layer"] == "断面" and q["fill"]]      # 図に出ている断面の縁


def break_line(A, S, P, q, polys=()):
    """破損面の線の節。P の両端を結び、器の側へふくらませる。器の側は、そばの断面・外形線から、無ければ端の向きから決める。"""
    a, z = np.array(P[0][:2], float), np.array(P[-1][:2], float); m = (a + z) / 2
    if np.hypot(*(z - a)) < 1: raise ValueError("破損面の線が短すぎます。割れた端から端まで引いてください")
    X = [T.to_mm(A, s["px"]) for s in S.values() if s["kind"] in D.TRACE_KINDS]; X = np.vstack(X) if X else np.zeros((0, 2)); X = X[np.hypot(*(X - m).T) < max(15, np.hypot(*(z - a)) * 1.5)] if len(X) else X
    body = X.mean(0) if len(X) else m - [0, 5] if abs(a[0] - z[0]) > abs(a[1] - z[1]) else m + [5 if m[0] >= 0 else -5, 0]
    return Q.broken(a, z, q["form"], q["n"], q["flip"], body, Q.room(polys, a, z))


CARRY = ("head", "over", "gap", "pw", "pen", "fade", "seed", "brk", "form", "gw", "sec")      # 線を作り直すとき、引き継ぐ持ち物


def gone_level(A, st, S, side, at, near, e):
    """「線無し」にした横線のうち、押した所にあったもの（新しい順）。同じ形・同じ傾きで戻す。外形線を直して端の位置が変わっていれば、戻さずに引き直す。"""
    for o in reversed(st["ops"][:st["n"]]):
        for s in o.get("back", []):
            if s["id"] in S or s["side"] != side: continue
            P = T.to_mm(A, s["px"]); P = P[np.argsort(P[:, 0])]; x = float(at[0])
            if not P[0, 0] - near <= x <= P[-1, 0] + near or abs(float(np.interp(x, P[:, 0], P[:, 1])) - float(at[1])) > max(near, .3): continue
            if s.get("by") == "level" and e is not None and abs(np.abs(P[:, 0]).max() - abs(e[1])) > 1: continue
            return s
    return None


def fresh(A, L, old, near=.4):
    """L のうち、すでに引いてある同じ種類の線に、全体がぴったり重なるものを除く（near＝実物の mm）。"""
    def pts(s): return np.asarray(geom.curve(made_nodes(A, s))[0], float)
    M = [(s["kind"] in ("section", "outline"), s.get("side"), pts(s)) for s in old if s.get("npx")]
    def same(s):
        if not s.get("npx"): return False
        P = pts(s); k = s["kind"] in ("section", "outline"); return any(k == b and s.get("side") == side and max(np.linalg.norm(X[:, None] - Y[None], axis=-1).min(1).max() for X, Y in ((P, Q), (Q, P))) < near + .3 for b, side, Q in M)      # 点の間が 0.5 mm なので、その分を足す
    return [s for s in L if not same(s)]


def stroke(c, A, id, kind, side, j):
    """線 1 本。曲線（nodes）は節をそのまま残す。位置は画像の画素で持つ。"""
    s = dict(id=id, kind=kind, side=side, ver=c["current"])
    if kind in D.BUNDLE: s.update(over=over_of(j), gap=gap_of(j), head="end" if j.get("head") == "end" else "start", **fade_of(j), **({"seed": str(j["seed"])[:40]} if j.get("seed") else {}))
    if kind in D.LINES and "pw" in j: s["pw"] = float(j["pw"])
    if kind == "grain" and j.get("form"): s.update(grain_form(j))
    if kind in D.LINES and j.get("pen"): s["pen"] = str(j["pen"])[:40]
    if kind in D.LINES and D.can_cut(s) and j.get("over"): s.update(over="none" if j["over"] == "none" else "side", gap=gap_of(j))
    if kind in D.LINES and j.get("sec"): s["sec"] = str(j["sec"])[:60]      # 断面の縁の線
    if kind in D.LINES and isinstance(j.get("brk"), dict): s["brk"] = brk_of(j["brk"])
    if j.get("nodes"):
        N = [[round(float(v), 3) for v in n] for n in j["nodes"]]
        if not 2 <= len(N) <= 400 or any(len(n) != 6 for n in N) or not np.abs(N).max() < 5000 or kind == "grain": raise ValueError("曲線の形が違います")
        xy = geom.curve(N)[0]; s["npx"] = T.to_px(A, np.reshape(N, (-1, 2))).reshape(-1, 6).round(3).tolist()
    else: xy = [[round(float(x), 3), round(float(z), 3)] for x, z in j["pts"]][:5000]
    if len(xy) < 2 or not np.abs(xy).max() < 5000: raise ValueError("線の点が足りないか、図から離れすぎています")
    return dict(s, px=T.to_px(A, xy).round(3).tolist())


def edge_open(c, A, S, s, at, more=()):
    """断面の 1 周の線 s を、点 at で分けたふつうの外形線に替える操作。more＝いっしょに足す線（破損面）。"""
    L, arcs = CT.split({**S, **{q["id"]: q for q in more}}, A, s, at); t = time.time_ns(); look = pen_of(c, "outline"); new = {q["id"] for q in more}
    return dict(op="edge", gone=[s["id"]], sec={i: s["id"] for i in arcs}, strokes=[*[dict(stroke(c, A, "s%d" % (t + n), look["kind"], s["side"], {**look, "sec": s["id"], **(dict(pts=p.tolist()) if q is None else dict(nodes=np.asarray(q).tolist()))}), by="split", **({"group": s["group"]} if s.get("group") else {})) for n, (p, q) in enumerate(L)], *[q for q in more if q["id"] in new]])


def edge_broken(c, A, S, o):
    """破損面の線の両端が断面の縁に乗っていれば、その間の縁と置き換える操作にする。乗っていなければ、線を足すだけ。"""
    b = o["stroke"]; e = T.to_mm(A, b["px"])[[0, -1]]
    for s in [s for s in S.values() if s["kind"] == "section"]:
        if not s.get("made"):
            if CT._arc(CT._ring(A, s)[0], float(LN.length(CT._ring(A, s)[0])[-1]), e): writable(c, D.layer_now(c, S, s)); return edge_open(c, A, S, s, [], [b])
            continue
        r = CT.swap(S, A, s["id"], e)
        if r:
            writable(c, D.LAYERS[0]); t = time.time_ns(); return dict(op="edge", gone=r[0], sec={b["id"]: s["id"]}, strokes=[*[dict(stroke(c, A, "s%d" % (t + n), q["kind"], q["side"], {**{x: q[x] for x in CARRY if x in q}, **(dict(pts=np.asarray(p).tolist()) if m is None else dict(nodes=np.asarray(m).tolist()))}), by="split") for n, (q, p, m) in enumerate(r[1])], b])
    return o


def made_nodes(A, s): return np.reshape(T.to_mm(A, np.reshape(s["npx"], (-1, 2))), (-1, 6)) if s.get("npx") else None


def noded(s, P):
    """手描きの線 → 曲線の節。まっすぐな線は両端だけにする。もとの線から 0.1 mm より離さない。"""
    P = np.asarray(P, float); v = P[-1] - P[0]; l = float(np.hypot(*v))
    if l > 0 and not s.get("closed") and float(np.abs((P - P[0]) @ [-v[1], v[0]]).max()) / l < .02: return [[*q] * 3 for q in (P[0], P[-1])]
    return geom.corners(P, tol=.1)


def to_axis(P, N=None, near=1.2, far=3.0):
    """断面（1 周の線 P・図の mm。N は節）の、中軸線のそばの丸まり・すき間を取り、内外の面をそのまま中軸線まで延ばして角でつなぐ。→ (点, 節, 動いた高さ)

    面の延ばし方は、手前 3 mm の傾きのまま（急なところは水平に）。直すのは中軸線から near mm まで（離れているときは、断面の端から near mm まで）。
    """
    P = np.asarray(P, float); P = P[:-1] if np.hypot(*(P[0] - P[-1])) < .01 else P; x0 = float(P[:, 0].min())
    if x0 > far: raise ValueError("断面の端が、中軸線から %.1f mm 離れています。欠けているところは、復元の線で描いてください" % x0)
    lim = max(x0, 0) + near; k = int(P[:, 0].argmax()); P = np.roll(P, -k, axis=0); i = np.flatnonzero(P[:, 0] < lim); a, b = int(i[0]), int(i[-1])      # P[a:b+1] を取り替える
    def end(Q):      # Q＝残る面（中軸線に近いほうから）
        m = Q[:, 0] < lim + 3; m[np.argmin(m) if not m.all() else len(m):] = False; q = Q[m] if m.sum() > 3 and np.ptp(Q[m][:, 0]) > .5 else Q[:1]; g = np.polyfit(q[:, 0], q[:, 1], 1)[0] if len(q) > 3 else 0.0
        return [0.0, float(Q[0, 1] - (g if abs(g) < .5 else 0.0) * Q[0, 0])]
    A, B = end(P[a - 1::-1]), end(P[b + 1:])
    if abs(A[1] - B[1]) < .3: raise ValueError("中軸線のところで、断面の内と外の面が重なります。節で直してください")
    if N is None: X = np.vstack([P[:a], [A, B], P[b + 1:], P[:1]]); return X, None, (A[1], B[1])
    N = np.asarray(N, float); N = N[:-1] if np.hypot(*(N[0, :2] - N[-1, :2])) < .01 else N; N = np.roll(N, -int(N[:, 0].argmax()), axis=0); i = np.flatnonzero(N[:, 0] < lim)
    H, L = (N[:i[0]].copy(), N[i[-1] + 1:].copy()) if len(i) else (N, N[:0])
    if not len(i):      # 近くに節が無い：中軸線にいちばん近い辺の間に入れる
        n = int(min(range(len(N)), key=lambda v: N[v, 0] + N[(v + 1) % len(N), 0])); H, L = N[:n + 1].copy(), N[n + 1:].copy()
    H[-1, 4:] = H[-1, :2]; f = L if len(L) else H; f[0, 2:4] = f[0, :2]; X = np.vstack([H, [A * 3, B * 3], L, H[:1]]); return None, X, (A[1], B[1])

def writable(c, name):
    for L in D.layers(c):
        if L["name"] == name and (L["lock"] or L["hide"]): raise ValueError("「%s」の層は%sです。「層」の欄で戻してください" % (L["name"], "ロック中" if L["lock"] else "非表示"))


def act(root, case, j):
    c, b = D.load(case); A = c["axes"][c["current"]]; st = read(case); k = j["op"]
    if j.get("rev") is not None and j["rev"] != store.rev(case): raise store.Stale("ほかの窓で先に変わっていたため、この操作は保存しませんでした")
    if k in ("undo", "redo"):
        n = st["n"] + (1 if k == "redo" else -1)
        if 0 <= n <= len(st["ops"]): st["n"] = n; save(case, st, dict(op=k, n=n))
        return
    if k == "layer":
        L = {q["name"]: q for q in D.layers(c)}.get(j["name"])
        if L is None: raise ValueError("その層はありません")
        c.setdefault("layers", {})[L["name"]] = dict(hide=bool(j["hide"]), lock=bool(j["lock"]) and not L["fixed"]); write(case / "case.json", c); save(case, st, dict(op=k, name=L["name"], **c["layers"][L["name"]])); return
    if k == "info":
        c["info"] = R.clean({**c.get("info", {}), **j["info"]} if j.get("part") else j["info"]); write(case / "case.json", c); save(case, st, dict(op=k, info=c["info"])); return
    if k == "done":        # 済みの印は人が付ける
        c[k] = bool(j["on"]); t = (case / "state.json").stat() if (case / "state.json").exists() else None; write(case / "case.json", c); save(case, st, dict(op=k, on=c[k]))
        if t: os.utime(case / "state.json", (t.st_atime, t.st_mtime))      # 図は変わらないので、書き出しより新しい扱いにしない
        return
    if k == "copy":        # ほかの資料から、共通の欄（空いている所だけ）か書式を写す
        o = store.read(case_dir(root, j["from"]) / "case.json")
        if j["what"] == "info": c["info"] = {**{q: v for q, v in o.get("info", {}).items() if q in COMMON}, **c.get("info", {})}
        elif j["what"] == "style": c.update({q: o[q] for q in ("fill", "scale", "pen") if q in o}, pens=Q.merge(Q.table(c), Q.table(o), used(st)), spec=o.get("spec"))
        else: raise ValueError("写すものの指定が違います")
        write(case / "case.json", c); save(case, st, dict(op=k, what=j["what"], source=j["from"])); return
    if k in ("pens", "spec"):      # 線種の表を直す・仕様を当てる
        if k == "pens": P = Q.clean(j["pens"]); lost = [p["name"] for p in Q.table(c) if p["id"] in used(st) - {p["id"] for p in P}]
        else: P = Q.merge(Q.table(c), Q.clean(Q.specs(root)["specs"][j["name"]]) if j["name"] else Q.FIRST, used(st)); lost = []
        if lost: raise ValueError("「%s」は、この資料の線に使っているので消せません" % "」「".join(lost))
        c["pens"] = P; c["spec"] = j["name"] if k == "spec" else c.get("spec"); write(case / "case.json", c); save(case, st, dict(op=k, name=c["spec"], pens=P)); return
    if k == "calibrate":
        if j.get("ver") != c["current"]: raise ValueError("画面の合わせの版が古くなっています。画面を再読み込みしてください")
        v = T.calibrate(c, j["pts"], float(j["cm"]), bool(j["flip"])); write(case / "case.json", c); save(case, st, dict(op=k, version=v, cm=j["cm"], flip=bool(j["flip"]))); return
    if "axis" in ([str(j.get("line"))] if k in ("edit", "nodes") else j.get("ids", []) if k == "del" else j.get("lines", {}) if k == "move" else []):      # 中軸線（図に引く線）を節で直す・動かす・もとに戻す
        def push(o): st.update(ops=st["ops"][:st["n"]] + [o], n=st["n"] + 1); save(case, st, o)

        def put(N):
            writable(c, D.LAYERS[1]); N = np.array(N, float)
            if N.ndim != 2 or N.shape[1] != 6 or not 2 <= len(N) <= 200 or not np.isfinite(N).all() or np.abs(N).max() > 5000: raise ValueError("曲線の形が違います")
            push(dict(op="axisline", npx=T.to_px(A, N.reshape(-1, 2)).reshape(-1, 6).round(3).tolist()))
        if b.get("provisional"): raise ValueError("先に、中軸線と縮尺を合わせてください")
        if k == "edit": return put(j["nodes"])
        if k == "nodes": raise ValueError("中軸線には、もう節があります")
        if k == "move":
            j["lines"] = {i: v for i, v in j["lines"].items() if i != "axis"}
            if not j["lines"]: return put(np.array(next(q["nodes"] for q in D.compose(case, st)["items"] if q["id"] == "axis"), float) + np.tile([float(v) for v in j["d"]], 3))
        if k == "del":
            j["ids"] = [i for i in j["ids"] if i != "axis"]
            if not j["ids"]:
                if not D.axis_line(st): raise ValueError("中軸線は消せません。長さや形は、節で直せます")
                writable(c, D.LAYERS[1]); push(dict(op="axisline", npx=None)); return
    if k == "version":
        if j["version"] not in c["axes"]: raise ValueError("その版はありません")
        c["current"] = j["version"]; write(case / "case.json", c); save(case, st, dict(op=k, version=j["version"])); return
    if k == "setting":
        if j.get("fill") in ("black", "gray", "white"): c["fill"] = j["fill"]
        if "scale" in j: c["scale"] = min(max(float(j["scale"]), 1), 10)
        if "pen" in j: c["pen"] = min(max(float(j["pen"]), .5), 3)
        write(case / "case.json", c); save(case, st, dict(op=k, fill=c["fill"], scale=c["scale"], pen=c.get("pen", 1))); return
    if b.get("provisional"): raise ValueError("先に、中軸線と縮尺を合わせてください")
    if k in ("add", "adopt", "edit", "level", "draft") and j.get("ver") != c["current"]: raise ValueError("画面の合わせの版が古いため、保存しませんでした。画面を再読み込みしてください")
    if k == "kick":      # 変化点で角を立てる。図に出す形だけを変え、引いてある線は変えない
        at = np.array(j["at"], float).reshape(-1, 2) if j.get("at") else np.zeros((0, 2))
        if len(at) > 400 or not np.isfinite(at).all() or np.abs(at).max(initial=0) > 5000: raise ValueError("変化点の形が違います")
        o = dict(op=k, mm=round(min(max(float(j.get("mm", .2)), .05), .5), 2), at=T.to_px(A, at).round(3).tolist()); st.update(ops=st["ops"][:st["n"]] + [o], n=st["n"] + 1); save(case, st, o); return
    if k == "fill":      # 線で閉じた範囲を塗る。残すのは押した点と色だけで、形は線から毎回作る
        F = j.get("fills") or []; at = np.array([q[:2] for q in F], float).reshape(-1, 2)
        if len(F) > 200 or not np.isfinite(at).all() or np.abs(at).max(initial=0) > 5000 or any(q[2] not in FL.COLORS for q in F): raise ValueError("塗る所の指定が違います")
        o = dict(op=k, at=T.to_px(A, at).round(3).tolist() if len(at) else [], color=[q[2] for q in F]); t = dict(ops=st["ops"][:st["n"]] + [o], n=st["n"] + 1)
        if len(at) and j.get("new") and not D.compose(case, t)["fills"][-1][3]: raise ValueError("線で閉じた範囲ではないので、塗れません。1 mm より広く空いている所がないか、確かめてください")
        st.update(t); save(case, st, o); return
    S = CT.add(D.replay(st), A)
    if k == "add":
        if j["kind"] == "line" and j.get("pen"): j = {**j, **pen_of(c, j["pen"])}
        elif j["kind"] in ("line", "dash", "unit") and "pw" in j: j = {**j, **look_of(j["kind"], j["pw"])}
        if j["kind"] not in D.KINDS | D.TRACE_KINDS or j["side"] not in D.SIDE: raise ValueError("線の種類が違います")
        if j.get("pen") == "broken" and j["kind"] == "line": j = {**j, "brk": brk_of(j.get("brk") or {})}; j["nodes"] = break_line(A, S, j.get("nodes") or j["pts"], j["brk"], edges(case, st))
        o = dict(op=k, stroke=stroke(c, A, "s%d" % time.time_ns(), j["kind"], j["side"], j)); writable(c, D.layer_now(c, S, o["stroke"]))
        if o["stroke"].get("pen") == "broken" and not j.get("free"): o = edge_broken(c, A, S, o)
        if j.get("cut") and "stroke" in o and o["stroke"].get("pen") == "hcut": o["stroke"]["cut"] = True      # 外形から中軸線までの切れる横線は、横線と同じ所で切る
        if j.get("group") and j["kind"] in D.BUNDLE:
            if j["group"] not in [g["id"] for g in D.play(st)[1]]: raise ValueError("その組はありません")
            o["stroke"]["group"] = j["group"]
    elif k == "adopt":      # 拾った線の候補のうち、人が採ったもの。1 回の操作として残す（元に戻すと、まとめて戻る）
        L = j["lines"][:800]; side = j["side"]; t = time.time_ns(); kind = j["kind"]; grp = {}
        if not L: raise ValueError("採る線が選ばれていません")
        if kind not in ("line", "faint", *D.TRACE_KINDS) or side not in D.SIDE: raise ValueError("線の種類が違います")
        if j.get("follow"):       # なぞった点の並びを、角とまっすぐな線を残した曲線の節に直す
            if len(L) != 1 or len(L[0]) < 2: raise ValueError("線が短すぎます")
            N = sketch.shape(np.asarray(L[0], float)[:, :2], .1)[0]; L = [sketch.loop([N])[0] if kind == "section" else N]
        elif kind == "section":      # 選んだ線を 1 周につなぐ
            L, far = sketch.loop(L); L = [L]
            if far > 3: raise ValueError("断面にする線の端が %.1f mm 離れていて、1 周につながりません。間の線も選ぶか、「なぞって引く」で 1 周なぞってください" % far)
        elif kind == "outline": L = sketch.chain(L)
        if kind == "faint" or kind == "line" and len(L) > 1 and j.get("over") and D.can_cut(dict(kind="line", pen=j.get("pen"))):      # まとめて採った線どうしは、新旧が分からないので切りあわせない
            if j.get("group") and j["group"] not in [g["id"] for g in D.play(st)[1]]: raise ValueError("その組はありません")
            grp = dict(group=j.get("group") or "g%d" % t, **({} if j.get("group") else dict(name="拾った線 %d" % (1 + sum(q["op"] == "adopt" and "name" in q for q in st["ops"][:st["n"]])))))
        P = pen_of(c, j["pen"]) if kind == "line" else {}; more = dict(over=j.get("over"), gap=j.get("gap", .4), fade=j.get("fade"), **{q: P[q] for q in ("pw", "pen") if q in P})
        X = [dict(stroke(c, A, "s%d" % (t + 1 + i), P.get("kind", kind), side, dict(more, nodes=n, seed=seed_of(n))), by="follow" if j.get("follow") else "pickup", **({"group": grp["group"]} if grp else {})) for i, n in enumerate(L)]
        o = dict(op=k, strokes=X, **grp, how=dict(poly=[[round(float(x), 2), round(float(z), 2)] for x, z in j["poly"]][:2000], sure=j.get("sure"), least=j.get("least"), seen=j.get("seen"), **({"follow": True} if j.get("follow") else {})))
        for s in X[:1]: writable(c, D.layer_of(s["kind"], side))
    elif k == "draft":      # 拾った線を、場所から外形線・断面・横線に分けて、まとめて描き入れる。元に戻すと、まとめて戻る
        F = draft.make(case, c, bool(j.get("hairs"))); t = time.time_ns(); L = []
        for i, q in enumerate(F):
            P = pen_of(c, q["pen"]) if q.get("pen") else {}; s = dict(stroke(c, A, "s%d" % (t + i), P.get("kind", q["kind"]), q["side"], dict(nodes=q["nodes"], **{x: P[x] for x in ("pw", "pen") if x in P})), by="draft", **({"cut": True, "cuts": q["cuts"]} if q.get("cuts") else {})); L.append(s)
        for s in L: writable(c, D.layer_of(s["kind"], s["side"]))
        gone = [i for i, s in S.items() if s.get("by") == "draft"]      # 前の下書きのうち、人が触れていない線は入れ替える
        if not L: raise ValueError("下書きにできる、はっきりした線が見つかりませんでした。「線を拾う」で候補から選んでください")
        L = fresh(A, L, [s for i, s in S.items() if i not in gone])
        if not L: raise ValueError("下書きの線は、どれもすでに引いてあります。やり直すときは、前の線を消すか、元に戻してから押してください")
        o = dict(op=k, strokes=L, gone=gone)
    elif k == "confirm":      # 下書きの線を、人が確かめた
        I = [i for i in map(str, j.get("ids") or S) if i in S and S[i].get("by") == "draft"]
        if not I: raise ValueError("確かめる下書きの線がありません")
        o = dict(op=k, ids=I)
    elif k == "level" and j.get("line") is None:      # 横線。押した高さに引く
        side = j["side"]; e = LV.reach(A, S, side, float(j["z"]), D.SEC_GAP * float(c["scale"])) if side in D.SIDE else None; s = gone_level(A, st, S, side, j["at"], float(j.get("near", 1)), e) if j.get("at") else None
        if s is None:
            if e is None: raise ValueError("その高さには、外形線・断面がありません。先に、なぞってください")
            z, x = e; P = pen_of(c, "hsolid"); s = dict(stroke(c, A, "s%d" % time.time_ns(), P["kind"], side, dict(nodes=[[0, z, 0, z, x / 3, z], [x, z, x * 2 / 3, z, x, z]], pw=P["pw"], pen=P["pen"])), by="level", cut=False)
        writable(c, D.layer_now(c, S, s)); o = dict(op="add", stroke=s)
    elif k in ("level", "hstyle"):      # 横線の切れ方。0＝切れ無し → 1＝外寄り 2 か所 → 2＝内寄り 1 か所 → 3＝線無し。to が無ければ、次の形へ
        I = list(dict.fromkeys(map(str, j.get("lines") or [j["line"]])))[:500]; mm = lambda q: T.to_mm(A, q["px"]); J, one, seen = [], [], set()
        for i in I:
            if i not in S or S[i].get("pen") not in ("hsolid", "hcut"): raise ValueError("横線（稜・段、ロクロ目）の線だけ、切れ方を切り替えられます")
            if i in seen: continue
            writable(c, D.layer_now(c, S, S[i])); M = D.row(S, i, mm)
            if M: [writable(c, D.layer_now(c, S, S[x])) for x in M[0]]; seen |= set(M[0]); J.append(M)
            else: one.append(i)
        now = D.cut_mode(S[one[0]]) if one else (2 if len(J[0][2]) == 1 and sum(J[0][2][0]) < 1 else 1 if J[0][2] else 0); to = int(j["to"]) if j.get("to") is not None else now + 1
        if to not in (0, 1, 2, 3): raise ValueError("切れ方の番号が違います")
        def whole(M): a, z = np.array(M[1], float); d = (z - a) / 3; return stroke(c, A, M[0][0], "line", S[M[0][0]]["side"], dict(nodes=[[*a, *a, *(a + d)], [*z, *(z - d), *z]]))
        P = pen_of(c, "hcut" if to in (1, 2) else "hsolid")
        if to == 3: o = dict(op="del", ids=one + [x for M in J for x in M[0]], back=[{**{q: v for q, v in S[i].items() if q != "cuts"}, **P, "cut": False} for i in one] + [{**S[M[0][0]], **whole(M), **P, "cut": False} for M in J])      # back＝同じ所をもう一度押したときに戻す形
        else: C = D.ONE if to == 2 else None; o = dict(op="cut", ids=one, join=[dict(ids=M[0], cuts=C, stroke=whole(M)) for M in J], cut=to > 0, cuts=C, **P)
    elif k == "mirror":      # 片側だけの図で、断面の外側の線を、中軸線の反対側へ写して外形線にする
        was = [i for i, s in S.items() if s.get("by") == "mirror"]; R0 = {i: s for i, s in S.items() if i not in was}; N, H, old = LV.mirror(A, R0); t = time.time_ns(); writable(c, D.LAYERS[1])      # 前に写した線は入れ替える
        if old: writable(c, D.layer_now(c, S, S[old]))
        rim = {q: S[old][q] for q in ("pw", "pen") if q in S[old]} if old else {}; L = [dict(stroke(c, A, "s%d" % t, "outline", "o", dict(nodes=N)), by="mirror"), dict(stroke(c, A, "s%d" % (t + 1), S[old]["kind"] if old else "outline", "o", dict(nodes=H, **rim)), by="mirror")]
        o = dict(op="adopt", strokes=L, gone=was + ([old] if old else []))
    elif k == "edit":
        s = S.get(j["line"])
        if s is None or not s.get("npx"): raise ValueError("節のある線だけ直せます")
        writable(c, D.layer_now(c, S, s)); o = dict(op=k, stroke=stroke(c, A, s["id"], s["kind"], s["side"], {**{q: s[q] for q in CARRY if q in s}, **{q: j[q] for q in ("nodes", "pts") if q in j}}))
    elif k == "toaxis":      # 断面を、中軸線につなぐ
        s = S.get(j.get("line")) or next((q for q in S.values() if q["kind"] == "section"), None)
        if s is None or s["kind"] != "section": raise ValueError("先に、断面をなぞってください")
        if s.get("made"): raise ValueError("断面の縁を線に分けてあります。中軸線までは、縁の線の端を延ばすか、線を足してつないでください")
        writable(c, D.layer_now(c, S, s)); X, N, _ = to_axis(T.to_mm(A, s["px"]), made_nodes(A, s)); o = dict(op="edit", stroke=stroke(c, A, s["id"], s["kind"], s["side"], dict(pts=X.tolist()) if N is None else dict(nodes=N.tolist())))
    elif k == "grain":      # 選んだ砂粒の印の、形と末端の太さを変える
        I = [i for i in (str(i) for i in j["lines"][:2000]) if i in S and S[i]["kind"] == "grain"]
        if not I: raise ValueError("砂粒の印を選んでください")
        for i in I: writable(c, D.layer_now(c, S, S[i]))
        o = dict(op=k, ids=I, **{q: v for q, v in grain_form(j).items() if q in j})
    elif k == "fade":      # 選んだかすれ線だけの、かすれ度を変える（組の、ほかの線は変えない）
        I = [i for i in (str(i) for i in j["lines"][:800]) if i in S and S[i]["kind"] == "faint"]
        if not I: raise ValueError("かすれ線を選んでください")
        for i in I: writable(c, D.layer_now(c, S, S[i]))
        o = dict(op=k, ids=I, **fade_of(j))
    elif k == "rough":      # 選んだ線に、線種はそのままで、かすれを付ける（fade）・外す（fade が null）・細くなる向きを替える（back）
        I = {}; v = fade_of(j).get("fade"); new = lambda r: dict(fade=r.get("fade", 50), back=not r.get("back")) if j.get("turn") else None if v is None else dict(fade=v, back=bool(r.get("back")))
        for i in [str(i) for i in j["lines"]][:2000]:
            if i not in S or S[i]["kind"] not in (*D.LINES, "faint"): continue
            writable(c, D.layer_now(c, S, S[i])); r = new(dict(fade=S[i].get("fade", 50), back=S[i].get("head") == "end") if S[i]["kind"] == "faint" else S[i].get("rough") or {})
            if r or S[i]["kind"] != "faint": I[i] = r
        if not I: raise ValueError("かすれを付けられるのは、線とかすれ線です")
        o = dict(op=k, lines=I)
    elif k == "loop":      # 描き出しと終わりを結合して閉じる（on）・結合を外す。形は画面でそろえたものを受け取る
        L = []
        for q in j["items"][:200]:
            s = S.get(q["line"])
            if s is None or s["kind"] not in (*D.LINES, "outline"): raise ValueError("線と外形線だけ、描き出しと結合できます")
            writable(c, D.layer_now(c, S, s)); L.append(stroke(c, A, s["id"], s["kind"], s["side"], {**{x: s[x] for x in ("pw", "pen") if x in s}, **{x: q[x] for x in ("nodes", "pts") if x in q}}))
        if not L: raise ValueError("線を選んでください")
        o = dict(op=k, strokes=L, on=bool(j.get("on")))
    elif k == "move":      # 選んだ線を、図の上で d（横・縦 mm）だけ動かす
        L = []; d = np.array([float(v) for v in j["d"]][:2])
        if not np.abs(d).max() < 2000: raise ValueError("動かす幅が大きすぎます")
        for i, to in list(j["lines"].items())[:2000]:
            s = S.get(i)
            if s is None: continue
            N = made_nodes(A, s); n = stroke(c, A, i, s["kind"], to if to in D.SIDE else s["side"], {**{q: s[q] for q in CARRY if q in s}, **(dict(nodes=(N + np.tile(d, 3)).tolist()) if N is not None else dict(pts=(T.to_mm(A, s["px"]) + d).tolist()))})
            writable(c, D.layer_now(c, S, s)); writable(c, D.layer_now(c, S, n)); L.append(n)
        if not L: raise ValueError("動かせる線がありません")
        o = dict(op=k, strokes=L)
    elif k == "nodes":      # 手描きの線を、節のある曲線に替える
        s = S.get(j["line"])
        if s is None or s.get("npx") or s["kind"] == "grain": raise ValueError("手描きの線を選んでください")
        writable(c, D.layer_now(c, S, s)); o = dict(op=k, strokes=[stroke(c, A, s["id"], s["kind"], s["side"], {**{q: s[q] for q in CARRY if q in s}, "nodes": noded(s, T.to_mm(A, s["px"]))})])
    elif k in ("split", "unite"):      # 線の分割と統合。引いてある線の形は変えない
        I = list(dict.fromkeys(str(i) for i in (j["lines"] if k == "unite" else [j["line"]])))[:100]; L = []
        if k == "split" and S.get(I[0], {}).get("kind") == "section":      # 断面の 1 周の線は、ここでふつうの外形線に替わる
            s = S[I[0]]; writable(c, D.layer_now(c, S, s)); at = np.array(j["at"], float).reshape(-1)[:2]
            if len(at) < 2 or not np.abs(at).max() < 5000: raise ValueError("分ける所の指定が違います")
            o = edge_open(c, A, S, s, [at]); st["ops"] = st["ops"][:st["n"]] + [o]; st["n"] += 1; save(case, st, o); return
        for i in I:
            s = S.get(i)
            if s is None or s["kind"] not in (*D.LINES, "outline"): raise ValueError("断面の縁は、先に「線を分ける」で分けると、まとめられるようになります" if s and s["kind"] == "section" else "分割と統合ができるのは、線と外形線です")
            writable(c, D.layer_now(c, S, s)); side = s["side"]; P = T.to_mm(A, s["px"]); N = made_nodes(A, s)
            if k == "unite" and j.get("nodes") is not None:      # 端の節を、別の線の端に重ねてつないだとき：動かした形を使い、手描きの線も節のある線に直してつなぐ
                if i == I[0]: N = np.array(j["nodes"], float)
                elif N is None: N = np.array(noded(s, P))
                if N.ndim != 2 or N.shape[1] != 6 or not np.abs(N).max() < 5000: raise ValueError("曲線の形が違います")
            L.append((s, P, N, side))
        by = {q[0].get("by") for q in L}; by = by.pop() if by <= {"pickup"} or by <= {"follow"} else k      # 拾った線・なぞった線の由来は引き継ぐ
        def made(i, s, side, P, N, w):
            if len(P if N is None else N) > (5000 if N is None else 400): raise ValueError("線の点が多くなりすぎます。本数を減らしてください")
            return dict(stroke(c, A, i, s["kind"], side, {**{q: s[q] for q in CARRY if q in s}, **(dict(pts=np.asarray(P).tolist()) if N is None else dict(nodes=np.asarray(N).tolist()))}), by=by, **w)
        if k == "split":
            s, P, N, side = L[0]; t = time.time_ns(); q = [float(v) for v in j["at"]][:2]
            if len(q) < 2 or not max(map(abs, q)) < 5000: raise ValueError("分ける所の指定が違います")
            o = dict(op=k, id=I[0], at=[round(v, 3) for v in q], strokes=[made("s%d" % (t + n) if n else I[0], s, side, *w) for n, w in enumerate(LN.split(s, P, N, q))])
        else:
            if len(L) < 2: raise ValueError("まとめる線を 2 本以上選んでください")
            if any(q[0].get("closed") for q in L): raise ValueError("閉じた線は、まとめられません")
            if len({(q[0]["kind"], q[0].get("pen"), q[0].get("pw")) for q in L}) > 1: raise ValueError("線種の違う線が混じっています。線種をそろえてから、まとめてください")
            s, _, _, side = L[0]; hc = s.get("pen") == "hcut"; P, N, w = LN.unite([q[:3] for q in L], hc)
            o = dict(op=k, ids=I, stroke=made(I[0], s, side, P, N, w))
    elif k == "smooth":      # 手描きの線を軽くならす。押すたびに、もう少しなめらかになる
        L = []
        for i in [str(i) for i in j["lines"]][:800]:
            s = S.get(i)
            if s is None or s.get("npx") or s["kind"] not in D.EASE: continue
            writable(c, D.layer_now(c, S, s)); side = s["side"]; P = T.to_mm(A, s["px"])
            L.append(stroke(c, A, i, s["kind"], side, {**{q: s[q] for q in CARRY if q in s}, "pts": D.ease(P, closed=bool(s.get("closed"))).tolist()}))
        if not L: raise ValueError("手描きで引いた線を選んでください。節のある曲線は「曲線を直す」で直せます")
        o = dict(op=k, strokes=L)
    elif k in ("order", "assign", "cutset", "rank", "group", "flip"):
        L = D.play(st)[1]; G = {g["id"]: g for g in L}
        def free(ids):
            for i in ids:
                if i not in S or not D.can_cut(S[i]): raise ValueError("かすれ線と、ハケ目・ミガキなどの線だけ、組にしたり新旧を変えたりできます")
                writable(c, D.layer_now(c, S, S[i]))
            return list(ids)
        if k == "group":
            name = str(j["name"]).strip()[:40]
            if not name: raise ValueError("組の名前を入れてください")
            if j.get("group") and j["group"] not in G: raise ValueError("その組はありません")
            o = dict(op=k, id=j.get("group") or "g%d" % time.time_ns(), name=name)
        elif k == "rank":
            if j["group"] not in G: raise ValueError("その組はありません")
            free(G[j["group"]]["members"]); o = dict(op=k, group=j["group"], to="old" if j["to"] == "old" else "new")
        elif k in ("order", "cutset") and j.get("lines"):      # 「線を選ぶ」で選んだ線に、まとめて
            I = free([str(i) for i in j["lines"]][:2000])
            if k == "cutset": o = dict(op=k, ids=I, **({"over": over_of(j)} if "over" in j else {}), **({"gap": gap_of(j)} if "gap" in j else {}))
            else: U = list(dict.fromkeys(S[i]["group"] if S[i].get("group") in G else i for i in I)); [free(G[u]["members"]) for u in U if u in G]; o = dict(op=k, units=U, to="old" if j["to"] == "old" else "new")
        else:
            i = free([j["line"]])[0]; g = S[i].get("group"); g = g if g in G else None
            if k == "order": free(G[g]["members"] if g else [i]); o = dict(op=k, unit=g or i, to="old" if j["to"] == "old" else "new")
            elif k == "flip":
                ids = free(G[g]["members"]) if g and j.get("all") else [i]; ids = [q for q in ids if S[q]["kind"] == "faint"]
                if not ids: raise ValueError("太い側があるのは、かすれ線だけです")
                o = dict(op=k, ids=ids)
            elif k == "assign":
                to = j.get("group")
                if to and to not in G: raise ValueError("その組はありません")
                o = dict(op=k, ids=[i], group=to or None)
            else: o = dict(op=k, ids=free(G[g]["members"]) if g else [i], gap=gap_of(j), over=over_of(j), **fade_of(j))
    elif k == "restyle":
        I = [str(i) for i in j.get("lines") or [j["line"]]][:2000]
        for i in I:
            if i not in S or S[i]["kind"] not in (*D.LINES, "outline"): raise ValueError("線種を変えられるのは、線と外形線です")
            writable(c, D.layer_now(c, S, S[i]))
        o = dict(op=k, ids=I, **(pen_of(c, j["pen"]) if j.get("pen") else look_of(j["kind"], j["pw"])), **(dict(over="none" if j["over"] == "none" else "side", gap=gap_of(j)) if j.get("over") else {}))
        if j.get("pen") == "broken":      # まっすぐに近い線は、弧かぎざぎざの形に替える。もう折れている線（原図から拾ったぎざぎざなど）は、形を残す
            L = []
            for i in I:
                s = S[i]; P = T.to_mm(A, s["px"]); v = P[-1] - P[0]; l = float(np.hypot(*v)); redo = bool(s.get("brk")) or l > 0 and float(np.abs((P - P[0]) @ [-v[1], v[0]]).max()) / l < .1 * l; q = brk_of({**(s.get("brk") or {}), **(j.get("brk") or {})})
                L.append(stroke(c, A, i, "line", s["side"], {**{x: s[x] for x in CARRY if x in s}, "pw": o["pw"], "pen": "broken", **(dict(brk=q, nodes=break_line(A, S, P, q, edges(case, st))) if redo else dict(nodes=made_nodes(A, s).tolist()) if s.get("npx") else dict(pts=P.tolist()))}))
            o = dict(op="nodes", strokes=L, pen="broken")
    elif k == "cut":      # 切れる横線の線を、切れる線と実線で切り替える。選んだ中に切れた線があれば、すべて実線にする
        I = [str(i) for i in j.get("lines") or [j["line"]]][:500]; mm = lambda q: T.to_mm(A, q["px"]); J, one, seen = [], [], set()
        for i in I:
            if i not in S or S[i]["kind"] not in D.LINES or S[i].get("pen") != "hcut": raise ValueError("切れる横線の線だけ、切れる線と実線を切り替えられます")
            writable(c, D.layer_now(c, S, S[i])); M = D.cut_parts(S, i, mm) if "cut" not in S[i] else None
            if not M: one.append(i)
            elif M[0][0] not in seen:
                P = np.array(M[1], float); d = (P[1] - P[0]) / 3; seen.add(M[0][0]); J.append(dict(ids=M[0], cuts=M[2], stroke=stroke(c, A, M[0][0], "line", S[i]["side"], dict(nodes=[[*P[0], *P[0], *(P[0] + d)], [*P[1], *(P[1] - d), *P[1]]]))))
        o = dict(op=k, ids=one, join=J, cut=not (J or any(S[i].get("cut") for i in one)))
    elif k == "del": I = [str(i) for i in j["ids"]]; [writable(c, D.layer_now(c, S, S[i])) for i in I if i in S]; o = dict(op=k, ids=I)
    else: raise ValueError("知らない操作です")
    st["ops"] = st["ops"][:st["n"]] + [o]; st["n"] += 1; save(case, st, o)
