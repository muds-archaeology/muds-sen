"""図を組み立てる部分。画面の表示と SVG の書き出しは、どちらもここが返す同じ部品を使う。

座標：x＝中軸線から右が正、z＝器のいちばん低い所から上が正（mm・実物の寸法）。線は画像の画素で持ち、表示のたびに今の合わせで mm に直す。
太さと間は「掲載したときの mm」で決め、縮尺の分だけ太くして実寸の図に描く。
"""
from __future__ import annotations

import html
import json
import zlib
from pathlib import Path

import numpy as np

from . import level as LV
from . import contour as CT
from . import fill as FL
from . import lines as LN
from . import pens as PN
from . import record as R
from . import store
from . import trace_case as T
from . import turns as TN
from .geom import crossings, curve, refit  # noqa: F401

PEN = dict(outline=.10, line=.06, thin=.05, axis=.05, bold=.10, dash=.06, unit=.05, section=.06)   # 掲載時の太さ [mm]

DASH = dict(dash=(.9, .5), unit=(1.4, .4, .2, .4))

SEC_GAP = .5              # 断面と線の間（掲載時 mm）。1/4 なら実物で 2.0 mm

FAINT = (.025, .065)        # かすれ線の太さ（掲載時 mm）：いちばん細い所と、そこに足す幅。

ROUGH_STEP = .35         # 選んだ線に付けるかすれの、濃い薄いの替わる間隔（掲載時 mm。かすれ線は .9）

SIDE_GAP = .12            # 切りあいで、上の線の両脇にあける隙間（掲載時 mm。仮の値。線ごとに変えられる）

GRAIN = .15               # 砂粒の印の太い端の幅（掲載時 mm）

KINDS = dict(line="線", thin="細線", bold="太線", dash="破線", unit="単位（鎖線）", grain="砂粒の印", faint="かすれ線")

LINES = ("line", "thin", "bold", "dash", "unit")     # 「線」の道具で引くもの。太さは線ごとに pw（掲載時 mm）で持つ。pw の無い古い線は PEN の太さ

WEIGHTS = (.04, .06, .10)

EASE = ("line", "thin", "bold", "dash", "unit", "faint")     # 手描きをならせる線

BUNDLE = ("faint",)     # 切りあいと新旧のある線。新しい線が古い線を切る

TRACE_KINDS = dict(section="断面", outline="外形線")

LAYERS = ["断面", "外形・口縁・中軸線", "調整・外面", "調整・内面", "試し描き"]    # 層は線の種類から自動で決まる（人は表示とロックだけを切り替える）

SIDE = dict(o="外面", i="内面")


CUTS = ([[.44, .48], [.78, .82]], [[.58, .64]])      # 途中を切る線の切れ目。中軸線の側から、長・中・短の 3 つに分ける（長さに対する割合）。短い線では 1 か所


def layer_of(kind, side): return {"section": LAYERS[0], "outline": LAYERS[1], "axis": LAYERS[1]}.get(kind) or "調整・" + SIDE[side]


def layers(c):
    """層の並びと、表示・ロックの今の状態。"""
    S = c.get("layers", {}); return [dict(name=n, hide=bool(S.get(n, {}).get("hide")), lock=bool(S.get(n, {}).get("lock")), fixed=False) for n in LAYERS]


def fields(c): return [[k, v] for k, v in {**R.BOOK, **R.SIZE, **R.LOOK}.items()]


def load(case: Path): c = store.read(case / "case.json"); return c, T.base(c)


def replay(st): return play(st)[0]


def play(st):
    """操作の記録から、今の線と、組の並び（どちらも古い順）を作る。並びの単位は組。組に入れていない線は、1 本で 1 組と数える。"""
    S, G, U = {}, {}, []
    def keep(v): return {q: v[q] for q in ("group", "gap", "over", "head", "kind", "pw", "pen", "by", "cut", "cuts", "closed", "rough", "sec") if q in v and v[q] != "draft"}      # 人が直した線は、下書きの印を外す
    def seen(s): return {**s, "by": "checked"} if s.get("by") == "draft" else s
    for o in st["ops"][:st["n"]]:
        k = o["op"]
        if k == "add":
            s = o["stroke"]; S[s["id"]] = s
            if s.get("group") not in G: U.append(s["id"])
        elif k in ("adopt", "draft"):      # 拾った候補をまとめて採ったもの・自動の下書き
            [S.pop(i, None) for i in o.get("gone", [])]
            if o.get("name") and o["group"] not in G: U.append(o["group"]); G[o["group"]] = o["name"]
            for s in o["strokes"]:
                S[s["id"]] = s
                if s.get("group") not in G: U.append(s["id"])
        elif k == "edit": s = o["stroke"]; S[s["id"]] = {**s, **keep(S.get(s["id"], {}))}
        elif k == "grain": S.update({i: {**S[i], **{q: o[q] for q in ("form", "gw") if q in o}} for i in o["ids"] if i in S})
        elif k == "fade": S.update({i: {**S[i], "fade": o["fade"]} for i in o["ids"] if i in S})
        elif k == "rough":      # 選んだ線に、かすれを付ける・度合いを変える・外す。かすれ線は、度合いと向きだけ
            for i, r in o["lines"].items():
                if i in S: S[i] = {**seen(S[i]), **(dict(fade=r["fade"], head="end" if r["back"] else "start") if S[i]["kind"] == "faint" else dict(rough=r))}
        elif k == "loop":      # 描き出しと終わりを結合して閉じる・外す
            for s in o["strokes"]: S[s["id"]] = {**s, **keep(S.get(s["id"], {})), "closed": o["on"]}
        elif k == "split":      # 1 本を、押した所で分ける。はじめの部分が、もとの番号を引き継ぐ（閉じた線は、そこで開く）
            i = o["id"]; w = keep(S.get(i, {})); [w.pop(q, None) for q in ("cut", "cuts", "closed", "by")]
            for s in o["strokes"]:
                S[s["id"]] = {**w, **s}
                if s["id"] != i and s["id"] not in U: U.insert(U.index(i) + 1 if i in U else len(U), s["id"])
        elif k == "edge":      # 断面の縁を、ふつうの線に置き換える・縁の一部を破損面に替える
            [S.pop(i, None) for i in o["gone"]]; U[:] = [u for u in U if u not in o["gone"]]
            for s in o["strokes"]:
                S[s["id"]] = s
                if s["id"] not in U and s.get("group") not in G: U.append(s["id"])
            for i, g in o.get("sec", {}).items():
                if i in S: S[i] = {**S[i], "sec": g}
        elif k == "unite":      # 選んだ線を 1 本にまとめる。線種などは、はじめの線のものを使う
            i = o["ids"][0]; w = keep(S.get(i, {})); [w.pop(q, None) for q in ("cut", "cuts", "closed", "by")]; [S.pop(q, None) for q in o["ids"][1:]]; S[i] = {**w, **o["stroke"]}
        elif k == "move":      # 線を動かす
            S.update({s["id"]: {**s, **keep(S.get(s["id"], {}))} for s in o["strokes"]})
        elif k == "confirm": S.update({i: seen(S[i]) for i in o["ids"] if i in S})      # 下書きを、人が確かめた
        elif k in ("smooth", "nodes"): S.update({s["id"]: {**s, **keep(S.get(s["id"], {})), **({q: s[q] for q in ("kind", "pw", "pen")} if o.get("pen") else {})} for s in o["strokes"]})      # pen＝形と一緒に線種も替えた（破損面）
        elif k == "del": [S.pop(i, None) for i in o["ids"]]
        elif k == "group":
            if o["id"] not in G: U.append(o["id"])
            G[o["id"]] = o["name"]
        elif k == "assign":
            for i in o["ids"]:
                if i in S:
                    S[i] = {**S[i], "group": o["group"]}
                    if i in U: U.remove(i)
                    if o["group"] not in G: U.append(i)
        elif k == "cutset":
            for i in o["ids"]:
                if i in S: S[i] = {**S[i], **{q: o[q] for q in ("gap", "over") if q in o}, **({"fade": o["fade"]} if "fade" in o and S[i]["kind"] == "faint" else {})}
        elif k == "cut":      # ロクロ目の線の、切れる・切れない。切れ切れに採った横線（join）は、1 本の線にまとめる
            for i in o["ids"]:
                if i in S:
                    S[i] = {**seen(S[i]), "cut": o["cut"], **{q: o[q] for q in ("kind", "pw", "pen") if q in o}}
                    if "cuts" in o: S[i] = {**{q: v for q, v in S[i].items() if q != "cuts"}, **({"cuts": o["cuts"]} if o["cuts"] else {})}      # 切れ方を選んだとき。空＝決まった位置
            for q in o["join"]: i = q["ids"][0]; S[i] = {**q["stroke"], **keep(S.get(i, {})), "id": i, "cut": o["cut"], "cuts": q["cuts"], **{x: o[x] for x in ("kind", "pw", "pen") if x in o}}; [S.pop(x, None) for x in q["ids"][1:]]
        elif k == "restyle":
            for i in o["ids"]:
                if i in S: S[i] = {**seen(S[i]), "kind": o["kind"], "pw": o["pw"], "pen": o.get("pen"), **({q: o[q] for q in ("over", "gap")} if "over" in o and ("over" not in S[i] or S[i].get("pen") != o.get("pen")) else {})}
        elif k == "flip":
            for i in o["ids"]:
                if i in S: S[i] = {**S[i], "head": "start" if S[i].get("head") == "end" else "end"}
        elif k == "order":
            L = [u for u in U if u in o.get("units", [o.get("unit")])]; R = [u for u in U if u not in L]; U[:] = R + L if o["to"] == "new" else L + R      # まとめて動かしても、中の順は変えない
        elif k == "rank":      # 隣の組と入れ替える（間にある、組に入れていない線も越える）
            g = [u for u in U if u in G]; a = g.index(o["group"]); b = a + (1 if o["to"] == "new" else -1)
            if 0 <= b < len(g): t = g[b]; U.remove(g[a]); U.insert(U.index(t) + (1 if o["to"] == "new" else 0), g[a])
    at = {u: i for i, u in enumerate(U)}; key = lambda s: at.get(s["group"] if s.get("group") in G else s["id"], -1); S = {s["id"]: s for s in sorted(S.values(), key=key)}
    return S, [dict(id=u, name=G[u], members=[i for i, s in S.items() if s.get("group") == u]) for u in U if u in G]


def is_loop(s, q):
    """結合した線のうち、図の中で途切れずに一周しているもの。"""
    return bool(s.get("closed")) and not q["fill"] and float(np.hypot(*np.subtract(q["pts"][0], q["pts"][-1]))) < .02

def cut_dash(s, P, k):
    """切れる線の切れ目を、線の長さちょうどの破線の刻みで表す（掲載時 mm）。切れ目は s["cuts"]＝中軸線の側からの割合。無ければ決まった位置（CUTS）。"""
    P = np.asarray(P, float); l = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); C = s.get("cuts") or CUTS[0 if l > 15 else 1]
    if l < 1: return None
    if abs(P[0][0]) > abs(P[-1][0]): C = [[1 - e, 1 - a] for a, e in C[::-1]]
    t = [0.0, *(v for c in C for v in c), 1.0]; return [float(v) * l / k for v in np.diff(t)] + [l / k]


def split(P, on):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return [P[a:z] for a, z in zip(e[::2], e[1::2]) if z - a > 1]

def clip(pts, side):
    """中軸線の向こう側へ出た部分を切り落とす。戻り値：残った線の並び。"""
    g = -1.0 if side == "o" else 1.0; out, cur = [], []
    for i, p in enumerate(pts):
        inside = p[0] * g >= -.02           # 中軸線の上から始まる線を、丸めの差で切らない
        if i and inside != (pts[i - 1][0] * g >= -.02):
            a = pts[i - 1]; t = a[0] / (a[0] - p[0]); m = [0.0, a[1] + t * (p[1] - a[1])]; cur.append(m)
            if not inside: out.append(cur); cur = []
        if inside: cur.append(p)
    if cur: out.append(cur)
    return [q for q in out if len(q) > 1]

def ease(P, r=1.2, closed=False):
    """手描きの線の細かいふるえをならす。r＝ならす幅 [mm]（短い線では長さの 1/10 まで）。両端は動かさない（閉じた線では、つなぎ目もならす）。画面の ease と同じ計算。"""
    P = np.asarray(P, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; k = np.r_[True, np.diff(l) > 1e-9]; n = int(np.ceil(l[-1] / .5))
    if n < 4: return P
    t = np.linspace(0, l[-1], n + 1); Q = np.c_[tuple(np.interp(t, l[k], P[k, i]) for i in (0, 1))]; h = l[-1] / n; s = min(r, l[-1] / 10) / h; m = min(int(np.ceil(3 * s)), n); w = np.exp(-.5 * (np.arange(-m, m + 1) / s) ** 2); w /= w.sum()
    if closed: E = np.vstack([Q[-m - 1:-1], Q, Q[1:m + 1]]); E = np.c_[tuple(np.convolve(E[:, i], w, "valid") for i in (0, 1))]; E[-1] = E[0]; return E
    E = np.vstack([2 * Q[0] - Q[m:0:-1], Q, 2 * Q[-1] - Q[-2:-m - 2:-1]]); return np.c_[tuple(np.convolve(E[:, i], w, "valid") for i in (0, 1))]
ONE = [[.40, .44]]      # 調整を示す横線。中央よりやや内側（中軸線の側）の 1 か所だけを切る


def cut_mode(s):
    """横線の切れ方。0＝切れ無し、1＝外寄りに切る（決まった 2 か所・原図から読んだ切れ目）、2＝中央よりやや内側の 1 か所。"""
    if s.get("pen") != "hcut" or not s.get("cut"): return 0
    C = s.get("cuts"); return 2 if C and len(C) == 1 and sum(C[0]) < 1 else 1


def row(S, i, mm):
    """切れ切れの別々の線として入っている 1 本の横線。押した線と一直線に並ぶ、同じ側の続きを集める。戻り値＝（番号の並び, 両端 mm（中軸線の側から）, 切れ目の割合）。続きが無ければ None。"""
    def flat(s):
        P = np.asarray(mm(s), float); P = P[[0, -1]] if abs(P[0, 0]) < abs(P[-1, 0]) else P[[-1, 0]]; d = P[1] - P[0]; return P if abs(d[0]) > .5 and abs(d[1]) < .12 * abs(d[0]) + .1 else None
    ok = lambda s: s.get("pen") in ("hcut", "hsolid") and "cut" not in s and s.get("by") not in ("level", "draft"); me = flat(S[i]) if ok(S[i]) else None
    if me is None: return None
    g = np.sign(me.sum(0)[0]); L = [(j, f) for j, s in S.items() if j != i and ok(s) for f in [flat(s)] if f is not None and np.sign(f.sum(0)[0]) == g]; R = [(i, me)]
    while True:      # 近いものから順に足す。足した全体が一直線に乗る間だけ
        a, z = R[0][1][0], R[-1][1][1]; N = [(d, j, f, k) for j, f in L for d, k in ((abs(a[0]) - abs(f[1][0]), 0), (abs(f[0][0]) - abs(z[0]), 1)) if -.3 < d < 12]; new = None
        for d, j, f, k in sorted(N, key=lambda q: q[0]):
            T_ = [*R, (j, f)] if k else [(j, f), *R]; X = np.vstack([q for _, q in T_]); u = X[-1] - X[0]; off = np.abs((X - X[0]) @ [-u[1], u[0]]) / np.hypot(*u)
            if off.max() < .45: new = T_; L = [q for q in L if q[0] != j]; break
        if new is None: break
        R = new
    if len(R) < 2: return None
    a, z = R[0][1][0], R[-1][1][1]; w = z[0] - a[0]; C = [[round(float((p[1][0] - a[0]) / w), 4), round(float((q[0][0] - a[0]) / w), 4)] for (_, p), (_, q) in zip(R, R[1:]) if abs(q[0][0]) - abs(p[1][0]) > .2]
    return [j for j, _ in R], [a.tolist(), z.tolist()], C


def cut_parts(S, i, mm):
    """原図から拾って切れ切れに採ってある 1 本の横線。押した線と同じ高さ・同じ側の続きを集める。戻り値＝（番号の並び, つないだ線の両端 mm, 切れ目の割合）。"""
    def flat(s):
        P = mm(s); return (P[:, 0].min(), P[:, 0].max(), P[:, 1].mean()) if np.ptp(P[:, 1]) < .4 and np.ptp(P[:, 0]) > .5 else None
    me = flat(S[i]); 
    if me is None or S[i].get("by") != "pickup": return None
    side = np.sign(me[0] + me[1]); L = sorted((*f, j) for j, s in S.items() if s.get("pen") == "hcut" and s.get("by") == "pickup" and "cut" not in s for f in [flat(s)] if f and np.sign(f[0] + f[1]) == side and abs(f[2] - me[2]) < .4); n = [q[3] for q in L].index(i); a = e = n
    near = lambda p, q: -.3 < q[0] - p[1] < 25
    while a > 0 and near(L[a - 1], L[a]): a -= 1
    while e < len(L) - 1 and near(L[e], L[e + 1]): e += 1
    L = L[a:e + 1]
    if len(L) < 2: return None
    x0, x1 = L[0][0], L[-1][1]; z = sum((q[1] - q[0]) * q[2] for q in L) / sum(q[1] - q[0] for q in L); f = (lambda x: (x - x0) / (x1 - x0)) if side > 0 else (lambda x: (x1 - x) / (x1 - x0)); C = sorted(sorted((round(float(f(p[1])), 4), round(float(f(q[0])), 4))) for p, q in zip(L, L[1:]) if q[0] - p[1] > .2)
    return [q[3] for q in L], [[x0, z], [x1, z]], C

def grain(P, w, m=7):
    """砂粒の印：引き始めが細く、引き終わりが太い。"""
    a, e = np.array(P[0]), np.array(P[-1]); u = e - a; n = np.array([-u[1], u[0]]) / max(np.hypot(*u), 1e-6); t = np.linspace(-np.pi / 2, np.pi / 2, m); f = u / max(np.hypot(*u), 1e-6)
    return [a] + [e + w * (np.sin(v) * n + np.cos(v) * f) for v in t] + [a]

GRAIN_COMET = .8         # 砂粒の印・彗星形の、末端の円の直径の初めの値（掲載時 mm）


def comet(P, r, k):
    """砂粒の印・彗星形：引き終わりに塗りつぶした円、そこから引き始めへ 2 本の実線。図の上側は描き出しが細く円に向かって太くなる線、下側は細い線（縦に引いたときは左が太い線）。"""
    a, e = np.array(P[0], float), np.array(P[-1], float); u = e - a; L = float(np.hypot(*u)); h = min(.09 * k / 2, .35 * r); d = min(.025 * k / 2, .6 * h)
    t = np.linspace(0, 2 * np.pi, 37); c = np.c_[np.cos(t), np.sin(t)]; out = [e + r * c]
    if L <= r * 1.05: return out
    n, m = -u / L, r / L; s = (1 - m * m) ** .5; T_ = [e + r * (m * n + s * v) for v in (np.array([-n[1], n[0]]), np.array([n[1], -n[0]]))]      # 引き始めから円への接点
    up, low = sorted(T_, key=lambda q: (-q[1], q[0]) if abs(T_[0][1] - T_[1][1]) > .05 * r else (q[0], 0))
    def bar(p, q, w0, w): v = q - p; v = np.array([-v[1], v[0]]) / max(float(np.hypot(*v)), 1e-9); return np.array([p + w0 * v, q + w * v, q - w * v, p - w0 * v])
    c = lambda q, w: e + (q - e) * (r - w) / r      # 線の外の縁が、円の縁にそろう位置
    turn = lambda q: q if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)) > 0 else q[::-1]      # 回る向きを円とそろえる（逆だと、重なる所が白く抜ける）
    return out + [turn(bar(a, c(up, h), .6 * d, h)), turn(bar(a, c(low, d), d, d))]      # 太い線は、描き出しを細くする


def grain_item(s, P, k, fat):
    """砂粒の印の描き方：塗りつぶしは形（pts）、彗星形は引いた線（pts）と、塗る形の集まり（polys）。"""
    if s.get("form") != "comet": return dict(pts=grain(P, s.get("gw", s.get("pw", GRAIN)) * k * fat / 2, 25 if "gw" in s else 7), fill="#000")
    return dict(pts=[list(map(float, P[0])), list(map(float, P[-1]))], fill="#000", polys=[np.round(q, 3).tolist() for q in comet(P, s.get("gw", GRAIN_COMET) * k * fat / 2, k * fat)])


def grain_of(s): return dict(form=s.get("form", "solid"), gw=s.get("gw", s.get("pw", GRAIN_COMET if s.get("form") == "comet" else GRAIN)))


def resample(P, step, least=6):
    P = np.asarray(P, float); P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]]
    if len(P) < 2: return None
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = np.linspace(0, l[-1], max(int(np.ceil(l[-1] / step)), least) + 1); return u, np.c_[np.interp(u, l, P[:, 0]), np.interp(u, l, P[:, 1])]

def locate(u, C, h, Q):
    """点 Q を、線 C（u＝始めからの長さ）に沿った位置と、横のずれで表す。線の外（ずれが h を超える・両端より先）は inside が偽。"""
    a, v = C[:-1], np.diff(C, axis=0); L = np.maximum(np.linalg.norm(v, axis=1), 1e-9); inside, at, off = np.zeros(len(Q), bool), np.zeros(len(Q)), np.zeros(len(Q)); near = np.flatnonzero(((Q >= C.min(0) - h) & (Q <= C.max(0) + h)).all(1))
    if not len(near): return inside, at, off
    q = Q[near][:, None] - a; t = (q * v).sum(2) / L ** 2; d = np.linalg.norm(q - np.clip(t, 0, 1)[..., None] * v, axis=2); k = d.argmin(1); r = np.arange(len(k)); tk = t[r, k]; c = q[r, k]
    inside[near] = (d[r, k] <= h) & ~((k == 0) & (tk < 0)) & ~((k == len(a) - 1) & (tk > 1)); at[near] = u[k] + np.clip(tk, 0, 1) * L[k]; off[near] = np.where((-c[:, 0] * v[k, 1] + c[:, 1] * v[k, 0]) < 0, -1, 1) * d[r, k]; return inside, at, off

def fray(u, L, seed, j, fade, back, k, even=False, step=.9):
    """かすれの形：線に沿った位置 u（全長 L）ごとの、太さ（掲載時 mm）と、描く所。back＝終わりの側から細くなる、even＝端の無い閉じた線、step＝濃い薄いの替わる間隔（掲載時 mm）。"""
    t = np.full(len(u), .5) if even else 1 - u / L if back else u / L; f = float(fade) / 50; low = .04 + .4 * t ** 2; low = low - (1 - f) * (low + .34) if f < 1 else low + .35 * (f - 1)      # かすれ度：0＝途切れない、50＝もとの形、100＝よく途切れる
    g = np.random.default_rng(zlib.crc32(f"{seed}-{j}".encode())); kn = np.arange(0, L + 2 * k, step * k); v0 = (np.interp(u, kn, g.random(len(kn))) - .2) / .6; w = FAINT[0] + FAINT[1] * (1 - .6 * t) * (.15 + .85 * np.clip(v0, 0, 1))
    on = (v0 > low) | (not even) & (t * L < .8 * k); return w, on & (even | (t <= 1 - .12 * g.random() * min(f, 1)))

def roughen(out, S, k):
    """「かすれ」を付けた線を、線種の太さ・破線・切れ目を保ったまま、かすれた形（塗る形）に替える。1 本が分かれて描かれている所は、続きの線として扱う。"""
    G = {}
    for q in out:
        h = q.pop("hr", None); s = S.get(q["id"], {}); r = h[1] if h else s.get("rough")
        if r and q["w"] and not q["fill"]: G.setdefault((q["id"] or h[0], q["layer"]), (r, s, []))[2].append(q)
    for (i, _), (r, s, L) in G.items():
        M = [(q, resample(curve(q["nodes"])[0] if q["nodes"] else q["pts"], .04 * k)) for q in L]; M = [(q, m) for q, m in M if m is not None]; T0, x0 = sum(m[0][-1] for _, m in M), 0.0
        for q, (u, C) in M:
            w, on = fray(u + x0, T0, i, 0, r["fade"], bool(r.get("back")), k, bool(s.get("closed")), ROUGH_STEP); x0 += u[-1]; cut = np.ones(len(u), bool); whole = on.copy()
            if q["dash"]: d = np.cumsum(q["dash"] * (1 + len(q["dash"]) % 2)); cut = np.searchsorted(d, u % d[-1], "right") % 2 == 0
            if q.get("vis") is not None: cut = cut & np.any([(u >= a) & (u <= z) for a, z in q["vis"]] or [np.zeros(len(u), bool)], axis=0)
            e = np.flatnonzero(np.diff(np.r_[0, (on & cut).astype(int), 0])); P = []
            for a, z in zip(e[::2], e[1::2]):
                if z - a < 2: continue
                h = w[a:z] / PN.FAINT_W * q["w"] / 2
                if a and not whole[a - 1]: h[0] *= .5      # かすれて終わる端だけを細くする
                if z < len(u) and not whole[z]: h[-1] *= .5
                P.append(brush(C[a:z], h))
            q.update(polys=P, w=None, dash=None, fill="#000", rough=True, fade=r["fade"])

def spans(on, x):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return [(x[a], x[z - 1]) for a, z in zip(e[::2], e[1::2]) if z - a > 1]


def can_cut(s):
    """切りあいを示すかどうかを選べる線（ハケ目・カキ目・ヘラ記号・境・ミガキ・暗文・指頭圧痕・ケズリの単位と、人が足した線種）。外形線・横線・破損面などは選べない。"""
    return s["kind"] in BUNDLE or s["kind"] in LINES and bool(s.get("pen")) and s["pen"] not in (*PN.FIX, "pf")


def hides(B, Q, fat=0.0):
    """新しい線 B のために、下の線の点 Q（等間隔）が消える所。線どうしの切りあいでは、交わる所（と、端が突き当たる所）だけを切り、並んで走るだけの線は消さない。fat＝下の線の太さの半分。"""
    if (Q.max(0) < B["lo"]).any() or (Q.min(0) > B["hi"]).any(): return np.zeros(len(Q), bool)
    if not B.get("plain"): return covered(B, Q)
    inside, at, off = locate(B["u"], B["C"], B["h"], Q); w = B["hw"] + fat; R = B["gap"] + w
    near = inside & (np.abs(off) <= R) & np.any([(at >= a - 1e-6) & (at <= z + 1e-6) for a, z in B["spans"]] or [np.zeros(len(Q), bool)], axis=0); hit = np.zeros(len(Q), bool)
    if not near.any(): return hit
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; e = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0]))
    for a, z in zip(e[::2], e[1::2]):
        x = a + np.flatnonzero(off[a:z - 1] * off[a + 1:z] < 0); i = np.arange(a, z)
        if not len(x) and np.abs(off[a:z]).min() <= w and l[z - 1] - l[a] <= 4 * R: x = np.array([a + int(np.abs(off[a:z]).argmin())])
        if len(x): hit[i[np.abs(l[i][:, None] - l[x]).min(1) <= 4 * R]] = True
    return hit


def remains(P, L, fat, k):
    """線 P のうち、新しい線 L に切られずに残る所（線に沿った長さの始めと終わり）。切られていなければ None。"""
    R = resample(P, .03 * k)
    if R is None: return None
    u, Q = R; hit = np.zeros(len(u), bool)
    for B in L: hit |= hides(B, Q, fat)
    return [v for v in spans(~hit, u) if v[1] - v[0] > .06 * k] if hit.any() else None


def piece(q, a, z):
    """線の a から z まで（長さ）。曲線は、節のある曲線のまま切り出す。"""
    P = np.asarray(curve(q["nodes"])[0] if q["nodes"] else q["pts"], float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if not q["nodes"]:
        m = (l > a + 1e-6) & (l < z - 1e-6); return np.round(np.vstack([[np.interp(a, l, P[:, i]) for i in (0, 1)], P[m], [np.interp(z, l, P[:, i]) for i in (0, 1)]]), 3).tolist()
    I = curve(q["nodes"])[1]; N = np.asarray(q["nodes"], float); g = np.concatenate([[0.0], *(i + np.arange(1, n - m + 1) / (n - m) for i, (m, n) in enumerate(zip(I[:-1], I[1:])))]); s, e = np.interp([a, z], l, g); out = []
    for i in range(int(s), min(int(np.ceil(e - 1e-9)), len(N) - 1)):
        t0, t1 = max(s - i, 0), min(e - i, 1); c = [N[i, :2], N[i, 4:6], N[i + 1, 2:4], N[i + 1, :2]]
        def at(x, y, v): b = [(1 - x) * c[j] + x * c[j + 1] for j in range(3)]; b = [(1 - y) * b[j] + y * b[j + 1] for j in range(2)]; return (1 - v) * b[0] + v * b[1]
        p = at(t0, t0, t0), at(t0, t0, t1), at(t0, t1, t1), at(t1, t1, t1)
        if not out: out.append([*p[0], *p[0], *p[1]])
        else: out[-1][4:6] = p[1]
        out.append([*p[3], *p[2], *p[3]])
    return np.round(out, 3).tolist()


def sever(out, by, k):
    """ふつうの線（塗る形にしない線）を、上の新しい線の所で切る。もとの形（pts・nodes）は残し、見える所だけを vis に持つ。"""
    for q in out:
        L = by.get(q["id"])
        if not L or not q["w"] or q["fill"] or q["polys"] is not None or q.get("proj"): continue
        v = remains(curve(q["nodes"])[0] if q["nodes"] else q["pts"], L, q["w"] / 2, k)
        if v is not None: q["vis"] = v


def segment(out):
    """切られた線を、見える所ごとの線（segs）にする。"""
    for q in out:
        v = q.pop("vis", None)
        if v is not None and q["polys"] is None: q["segs"] = [piece(q, a, z) for a, z in v]


def covered(B, Q):
    """新しい線 B のために、下の線が消える所（B の両脇の、隙間の分）。"""
    inside, at, off = locate(B["u"], B["C"], B["h"], Q)
    if not inside.any(): return inside
    near = inside & (np.abs(off) <= B["gap"] + np.interp(at, B["u"], B["w"])); return near & np.any([(at >= a - B["gap"]) & (at <= z + B["gap"]) for a, z in B["spans"]] or [np.zeros(len(Q), bool)], axis=0)


def bundles(S, where, ok, k, fat):
    """かすれ線をまとめて作る。戻り値＝番号ごとの塗る形と、切りあいの組 (新しい, 古い)。新しい線から順に作り、古い線は、新しい線の側面で止める。
    where(s)＝(面, 図の点)、ok(面, x, z)＝描いてよい所。太さの乱数は線の番号から作るので、開き直しても同じ形になる。"""
    done, cuts, above, by = {}, set(), [], {}
    for s in reversed(list(S.values())):
        if s["kind"] not in BUNDLE:      # ハケ目・ミガキなどの線。切られた形は、仕上げの後に sever で作る
            if not can_cut(s): continue
            side, P, *vis = where(s); R0 = resample(P, .1 * k)
            if R0 is None: continue
            u, C = R0; w = s.get("pw", PEN[s["kind"]]) * k * fat / 2; on = ok(side, C[:, 0], C[:, 1])
            if vis and not vis[0].all(): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]; on = on & (np.interp(u, l, vis[0].astype(float)) > .5)
            for B in above:
                if B["side"] != side or (s.get("group") and B["group"] == s["group"]) or not (B.get("plain") or "over" in s): continue      # 切りあいを選べなかった頃に引いた線は、かすれ線では切らない（前の図を変えない）
                hit = on & hides(B, C, w)
                if hit.any(): on = on & ~hit; cuts.add((B["id"], s["id"])); by.setdefault(s["id"], []).append(B)
            if s.get("over") in ("side", "all"): g = float(s.get("gap", SIDE_GAP * k)); h = 2 * (g + w) + k; above.append(dict(id=s["id"], side=side, plain=True, u=u, C=C, hw=w, gap=g, h=h, group=s.get("group"), spans=spans(on, u), lo=C.min(0) - h, hi=C.max(0) + h))
            continue
        side, P = where(s); R0 = resample(P, .18 * k); done[s["id"]] = out = []
        if R0 is None: continue
        x, Q = R0; d = np.gradient(Q, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; M = np.c_[-d[:, 1], d[:, 0]]; w, on = fray(x, x[-1], s.get("seed", s["id"]), 0, s.get("fade", 50), s.get("head") == "end", k); w = w * s.get("pw", PN.FAINT_W) / PN.FAINT_W * k * fat / 2; drawn = []
        f = np.linspace(0, x[-1], max(int(np.ceil(x[-1] / (.03 * k))), 2) + 1); Qf = np.c_[np.interp(f, x, Q[:, 0]), np.interp(f, x, Q[:, 1])]
        whole = spans(on & ok(side, Q[:, 0], Q[:, 1]), x); on = np.any([(f >= a - 1e-9) & (f <= z + 1e-9) for a, z in whole] or [np.zeros(len(f), bool)], axis=0)
        for B in above:
            if B["side"] != side or (s.get("group") and B["group"] == s["group"]): continue      # 同じ組の中では切りあわない
            hit = on & hides(B, Qf)
            if hit.any(): on &= ~hit; cuts.add((B["id"], s["id"]))
        for a, z in spans(on, f):
            if z - a < .06 * k: continue
            drawn.append((a, z)); y = np.r_[a, x[(x > a + 1e-6) & (x < z - 1e-6)], z]; h = np.interp(y, x, w); c = np.c_[np.interp(y, x, Q[:, 0]), np.interp(y, x, Q[:, 1])]; e = np.c_[np.interp(y, x, M[:, 0]), np.interp(y, x, M[:, 1])]; first, last = (x[0], None) if s.get("head") != "end" else (None, x[-1])      # かすれて終わる端だけを細くする。切られた端と引き始めはそろえる
            if a != first and any(abs(a - p) < .04 * k for p, _ in whole): h[0] *= .5
            if z != last and any(abs(z - q) < .04 * k for _, q in whole): h[-1] *= .5
            out.append(brush(c, h, e))
        g = float(s["gap"]) if "gap" in s else SIDE_GAP * k
        if s.get("over", "side") != "none": above.append(dict(id=s["id"], side=side, u=x, C=Q, h=2 * g + float(w.max()), w=w, group=s.get("group"), gap=g, spans=drawn, lo=-np.inf, hi=np.inf))
    return done, cuts, by


def faint_look(c, L):
    """線の候補（曲線の節と、かすれ度・乱数の種）→ かすれ線にしたときの塗る形。保存はしない。"""
    pens = {p["id"]: p for p in PN.table(c)}; S = {str(i): PN.dress(pens, dict(q, id=str(i), kind="faint", head="start", group="g", xy=curve(N)[0])) for i, (N, q) in enumerate(L)}
    W, *_ = bundles(S, lambda s: ("t", np.array(s["xy"], float)), lambda side, x, z: np.ones(len(x), bool), float(c["scale"]), float(c.get("pen", 1))); return [W[str(i)] for i in range(len(L))]


def shape(c, S):
    """図のある範囲：高さの並びと、外の半径。中軸線の高さと、なぞった外形・断面のいちばん外まで。"""
    A = c["axes"][c["current"]]; x = [np.abs(T.to_mm(A, s["px"])[:, 0]).max() for s in S.values() if s["kind"] in TRACE_KINDS]; return np.array([0, A["top"]]), np.full(2, max(x) if x else 1e6)


def outside(F0, P):
    """線の全体が図の外にあるか（外なら試し描き）。"""
    P = np.asarray(P, float); return not bool((np.abs(P[:, 0]) <= np.interp(P[:, 1], *F0, -1, -1) + .5).any())

def touches(A, S, P, near=1.5):
    """線の端が、なぞった外形線・断面に接しているか。割れ口の先へ延ばす破線などは、器の高さの外にあっても図の線にする。"""
    E = np.asarray(P, float)[[0, -1]]; return any((np.linalg.norm(T.to_mm(A, q["px"])[None] - E[:, None], axis=-1) < near).any() for q in S.values() if q["kind"] in TRACE_KINDS)


def layer_now(c, S, s):
    """その線が今入っている層。"""
    if s.get("sec"): return LAYERS[0]
    A = c["axes"][c["current"]]; P = T.to_mm(A, s["px"]); return LAYERS[-1] if s["kind"] not in TRACE_KINDS and s.get("pen") != "broken" and outside(shape(c, S), P) and not touches(A, S, P) else layer_of(s["kind"], "o" if P[:, 0].mean() < 0 else "i")


def brush(C, h, E=None):
    """線 C を、太さの半分 h で塗る形にする。両端は丸く収める。丸めた分だけ中へ縮めるので、線の長さは変わらない。E＝横の向き。
    前半が左の縁、後半が右の縁の逆順。"""
    C, h = np.asarray(C, float), np.asarray(h, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; l = float(u[-1])
    if E is None: d = np.gradient(C, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; E = np.c_[-d[:, 1], d[:, 0]]
    if l < 1e-6: return np.vstack([C, C[::-1]]).round(3).tolist()
    a, z = (float(min(v, l / 2.01)) for v in (h[0], h[-1])); v = np.r_[a, u[(u > a + 1e-6) & (u < l - z - 1e-6)], l - z]; f = np.radians([0, 15, 30, 45, 60, 75]); at = lambda A, x: np.c_[tuple(np.interp(x, u, A[:, i]) for i in (0, 1))]
    s = np.r_[a - a * np.cos(f), v, l - z + z * np.cos(f[::-1])]; w = np.minimum(np.interp(v, u, h), l / 2.01); w[0], w[-1] = a, z; w = np.r_[a * np.sin(f), w, z * np.sin(f[::-1])]; c, e = at(C, s), at(np.asarray(E, float), s); return np.vstack([c + e * w[:, None], (c - e * w[:, None])[::-1]]).round(3).tolist()

LOW = .4                # 線より、これより下にある断面は、行く手をふさぐものと見ない（くぼんだ上端の線を、中ほどで切らない）

REACH = .8              # なぞった線の端を、相手の線に合わせる範囲（図の mm）

def near_line(P, q):
    """折れ線 P の上で、q にいちばん近い点と、その距離。"""
    a, v = P[:-1], np.diff(P, axis=0); t = np.clip(((q - a) * v).sum(1) / np.maximum((v * v).sum(1), 1e-12), 0, 1); X = a + v * t[:, None]; d = np.hypot(*(X - q).T); i = int(d.argmin()); return X[i], float(d[i])

def meet(out, S, gap):
    """なぞった図の線の端をそろえる。記録した線は変えず、描くときだけに効く。
    1) 口縁の線と内面の横線（中軸線から断面の側へ引いた、ほぼ水平な線）は、断面にぶつけず、gap だけ手前で止める。
    2) 外形線の端どうし、外形線と破線の端、外形線と細い線の端が、わずかに離れたり行き過ぎたりしている所は、相手の線の上で終える。"""
    kind = lambda q: S.get(q["id"], {}).get("kind"); L = [q for q in out if q["w"] and not q["polys"] and not q["fill"] and not q.get("sec") and not S.get(q["id"], {}).get("closed") and len(q["pts"]) > 1]
    sec = [np.asarray(q["pts"], float) for q in out if kind(q) == "section"]; edge = [q for q in L if kind(q) == "outline"]
    K = []
    for s in sec: s = np.vstack([s, s[:1]]); u = LN.length(s); f = np.linspace(0, u[-1], int(u[-1] / .05) + 2); K.append(np.c_[np.interp(f, u, s[:, 0]), np.interp(f, u, s[:, 1])])
    K = np.vstack(K) if K else np.zeros((0, 2))
    for q in edge + [q for q in L if kind(q) in ("line", "thin", "bold") and q["layer"].endswith("内面")]:
        P = np.asarray(q["pts"], float); lo, hi = np.argmin(P[:, 0]), np.argmax(P[:, 0]); v = P[hi] - P[lo]
        if not sec or P[hi, 0] < 5 or v[0] < 3 or abs(v[1]) > .15 * v[0]: continue
        u = LN.length(P); f = np.linspace(0, u[-1], max(int(u[-1] / .1), 2)); C = np.c_[np.interp(f, u, P[:, 0]), np.interp(f, u, P[:, 1])]; fwd = P[-1, 0] > P[0, 0]; o = np.arange(len(f)) if fwd else np.arange(len(f))[::-1]
        bad = [i for i in o if C[i, 0] > 1 and ((B := K[K[:, 1] > C[i, 1] - LOW]) - C[i]).size and np.hypot(*(B - C[i]).T).min() < gap]
        if not bad: continue
        a, b = (0, f[bad[0]]) if fwd else (f[bad[0]], u[-1])
        if b - a < 1: continue
        X, N = LN.part(P, q["nodes"], a, b); q["pts"] = np.round(X, 3).tolist(); q["nodes"] = None if N is None else np.round(N, 3).tolist()
    def put(q, i, x):
        if q["nodes"]: d = np.asarray(x) - q["nodes"][i][:2]; q["nodes"][i] = [round(float(v + d[k % 2]), 3) for k, v in enumerate(q["nodes"][i])]; q["pts"] = curve(q["nodes"])[0]; q["pts"] = np.round(q["pts"], 3).tolist()
        else: q["pts"][i] = [round(float(v), 3) for v in x]
    for n, q in enumerate(edge + [q for q in L if kind(q) == "dash"]):      # 端どうし（先に描いた外形線の端に合わせる）
        for i in (0, -1):
            e = np.array(q["pts"][i], float); c = [(float(np.hypot(*(np.array(r["pts"][j], float) - e))), m, j) for m, r in enumerate(edge[:n]) for j in (0, -1)]
            if c and 0 < min(c)[0] < REACH: _, m, j = min(c); put(edge[m], j, q["pts"][i]) if kind(q) == "outline" and len(q["pts"]) == 2 < len(edge[m]["pts"]) else put(q, i, edge[m]["pts"][j])      # まっすぐな口縁・裾の線は傾けず、曲がった線の端を寄せる
    for q in L:      # 細い線の端 → 外形線
        if q in edge or kind(q) not in ("line", "thin", "bold"): continue
        for i in (0, -1):
            e = np.array(q["pts"][i], float)
            if abs(e[0]) < .3 or len(q["pts"]) < 2: continue
            c = [near_line(np.asarray(r["pts"], float), e) for r in edge]; x, d = min(c, key=lambda v: v[1]) if c else (None, 9)
            if d >= REACH: continue
            P = np.asarray(q["pts"], float); w = P if i == 0 else P[::-1]; u = LN.length(w); b = np.array([np.interp(min(1.0, u[-1]), u, w[:, k]) for k in (0, 1)]); t = (e - b) / max(np.hypot(*(e - b)), 1e-9); T0, T1 = e - t * REACH * 1.5, e + t * REACH * 1.5      # 線の向きに延び縮みさせて、外形線と交わる所
            hit = []
            for r in edge:
                R0 = np.asarray(r["pts"], float); a, v = R0[:-1], np.diff(R0, axis=0); g = T1 - T0; D0 = g[0] * v[:, 1] - g[1] * v[:, 0]; ok = np.abs(D0) > 1e-9; h = a - T0; D0 = np.where(ok, D0, 1); s = (h[:, 0] * v[:, 1] - h[:, 1] * v[:, 0]) / D0; m = (h[:, 0] * g[1] - h[:, 1] * g[0]) / D0; hit += [T0 + g * k for k in s[ok & (s >= 0) & (s <= 1) & (m >= 0) & (m <= 1)]]
            if not hit and d <= (q["w"] + min(r["w"] for r in edge)) / 2: continue      # もう触れている：動かすと線が傾く
            if not hit and abs((x - e) @ [-t[1], t[0]]) > .5 * d: continue      # 外形線とほぼ平行に走る線：寄せると真横にずれて傾くので、動かさない
            x = min(hit, key=lambda k: np.hypot(*(k - e))) if hit else x
            if q["nodes"] is None and (x - e) @ t < 0:      # 行き過ぎた分は、切り戻す
                keep = [k for k in range(len(P)) if (P[k] - x) @ t < -1e-6 or np.hypot(*(P[k] - x)) > 2 * REACH]
                if len(keep) >= 1 and len(P) > 2: Q0 = [q["pts"][k] for k in keep]; q["pts"] = [x.round(3).tolist()] + Q0 if i == 0 else Q0 + [x.round(3).tolist()]; continue
            put(q, i, x)

def finish(out, S, axis):
    """描く前の仕上げ。破線の刻みを長さに合わせ、中軸線で終わる線の端が中軸線の外へ出ないようにする。axis＝中軸線の太さ（図の mm）。"""
    for q in out:
        kind = S.get(q["id"], {}).get("kind")
        if not q["w"] or q["fill"] or S.get(q["id"], {}).get("closed"): continue
        if kind in LINES:
            for i in (0, -1):
                if len(q["pts"]) < 2 or abs(q["pts"][i][0]) > .03: continue
                x = max(q["w"] - axis, 0) / 2 * np.sign(q["pts"][1 if i == 0 else -2][0]); q["pts"][i] = [round(float(x), 3), q["pts"][i][1]]
                if q["nodes"]: q["nodes"][i] = [round(float(x), 3), *q["nodes"][i][1:]]
        if q["dash"] and kind not in ("line", "thin", "bold"):
            P = np.asarray(curve(q["nodes"])[0] if q["nodes"] else q["pts"], float); l = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); d = q["dash"]; p = sum(d) * (1 + len(d) % 2)
            q["dash"] = None if l < (p + d[0]) / 2 else [round(v * l / (max(1, round((l - d[0]) / p)) * p + d[0]), 4) for v in d]      # 両端が、線で終わるようにする

def axis_ends(A, L):
    """なぞった図の中軸線の両端。外形・断面（と復元の破線）に当たる所で止め、上にも下にも出さない。当たる線が無い側は、外形・断面のいちばん高い・低い所まで。"""
    E = [P for k, P in L if k in TRACE_KINDS]
    if not E: return [[0, A["top"]], [0, 0]]
    z = np.concatenate(E)[:, 1]; hi, lo = float(z.max()), float(z.min()); mid = (hi + lo) / 2
    hit = [float(v) for k, P in L if k in TRACE_KINDS or k == "dash" for v in (*crossings(P[:, ::-1], 0.0), *(q[1] for q in P[[0, -1]] if abs(q[0]) < .3))]
    return [[0, max([v for v in hit if mid < v <= hi], default=hi)], [0, min([v for v in hit if lo - 1 <= v < mid], default=lo)]]

def kick_of(st, mm):
    """角を立てる変化点（最後の記録）。mm＝記録の点を図の mm にする式。図に出す形だけのもので、線や計測した点の座標は変えない。"""
    o = next((o for o in reversed(st["ops"][:st["n"]]) if o["op"] == "kick"), None)
    return o and dict(mm=o["mm"], at=mm(o) if o["at"] else [])


def axis_line(st):
    """人が節で直した中軸線（節を画素で）。直していなければ None＝計算で引く。図に引く線だけのもので、中軸線の位置（x＝0）と縮尺は変えない。"""
    return next((o["npx"] for o in reversed(st["ops"][:st["n"]]) if o["op"] == "axisline"), None)

def bite(out, S, near=2.5):
    """破損面の線が断面の端に引いてあれば、断面の縁をその線の形にする（黒く塗った断面では、線だけでは埋もれて見えないため）。断面のもとの形（base）は残し、線を消せば戻る。"""
    L = [s for s in S.values() if s.get("pen") == "broken"]
    for q in [q for q in out if L and q["layer"] == "断面" and q["fill"] and not q.get("made") and len(q["pts"]) > 3]:
        N = np.array(q.get("nodes") or [[*p] * 3 for p in q["pts"]], float); N = np.vstack([N, N[:1]]) if np.hypot(*(N[0, :2] - N[-1, :2])) > .01 else N; done = False
        for s in L:
            i = [o for o in out if o["id"] == s["id"]]; B = np.array((i[0].get("nodes") or [[*p] * 3 for p in i[0]["pts"]]) if i else [], float)
            if len(B) < 2: continue
            T_ = np.linspace(0, 1, 25)[:, None]; C = lambda a, b, u: (1 - u) ** 3 * a[:2] + 3 * (1 - u) ** 2 * u * a[4:6] + 3 * (1 - u) * u * u * b[2:4] + u ** 3 * b[:2]; G = np.array([C(a, b, T_) for a, b in zip(N, N[1:])]); at = []
            for e in (B[0, :2], B[-1, :2]):
                d = np.linalg.norm(G - e, axis=-1); g, u = np.unravel_index(int(d.argmin()), d.shape); at.append((int(g), float(T_[u, 0]), float(d.min())))
            if max(at[0][2], at[1][2]) > near: continue
            (g0, u0, _), (g1, u1, _) = at
            if (g0, u0) > (g1, u1): g0, u0, g1, u1, B = g1, u1, g0, u0, B[::-1][:, [0, 1, 4, 5, 2, 3]]
            def cut(a, b, u):      # 節 a・b の間を u で分ける
                m = lambda p, v: p + (v - p) * u; e0, e1, e2, e3 = a[:2], a[4:6], b[2:4], b[:2]; q0, q1, q2 = m(e0, e1), m(e1, e2), m(e2, e3); r0, r1 = m(q0, q1), m(q1, q2); x = m(r0, r1); return np.r_[a[:4], q0], np.r_[x, r0, r1], np.r_[b[:2], q2, b[4:]]
            a, x, _ = cut(N[g0], N[g0 + 1], u0); H = np.vstack([N[:g0], [a], [x]]); _, y, b = cut(N[g1], N[g1 + 1], u1); E = np.vstack([[y], [b], N[g1 + 2:]])
            sec = lambda M: float(sum(np.linalg.norm(np.diff(C(v, w, T_), axis=0), axis=1).sum() for v, w in zip(M, M[1:]))); I = np.vstack([[x], N[g0 + 1:g1 + 1], [y]]); whole = sec(N); mid = whole - sec(H) - sec(E)
            if g0 == g1: I = np.vstack([cut(x, b, (u1 - u0) / (1 - u0 + 1e-9))[0:2]])
            H[-1, 4:] = H[-1, :2]; E[0, 2:4] = E[0, :2]; l = float(np.hypot(*(B[0, :2] - B[-1, :2])))
            if min(mid, whole - mid) > 2.5 * l + 3: continue
            if mid <= whole - mid: N = np.vstack([H, B, E])
            else: I = I.copy(); I[0, 2:4] = I[0, :2]; I[-1, 4:] = I[-1, :2]; N = np.vstack([I, B[::-1][:, [0, 1, 4, 5, 2, 3]], I[:1]])
            N[-1, 4:] = N[-1, :2]; done = True
        if done:
            V = np.round(N, 3).tolist()
            if q.get("nodes"): q["base"] = q["nodes"]; q["nodes"] = V
            q["pts"] = np.round(curve(V)[0], 3).tolist()


def compose(case: Path, st):
    """なぞった図。線は画像の画素で持っているので、今の合わせで mm に直すだけ（曲線は曲線のまま写る）。"""
    c, b = load(case); A = c["axes"][c["current"]]; k = float(c["scale"]); fat = float(c.get("pen", 1)); out = []; pens = {p["id"]: p for p in PN.table(c)}; ink = {"black": "#000", "gray": "#aaa", "white": "#fff"}[c.get("fill", "black")]
    def add(grp, layer, who, pts, w=None, dash=None, fill=False, id=None, nodes=None, polys=None):
        out.append(dict(polys=polys, grp=grp, nodes=nodes, layer=layer, who=who, pts=np.round(pts, 3).tolist(), w=None if w is None else round(w * k * fat, 3), dash=dash and [round(v * k, 3) for v in dash], fill=fill, id=id))
    S = {i: PN.dress(pens, s) for i, s in replay(st).items()}; mm = lambda s: T.to_mm(A, s["px"]); S = CT.add(S, A)
    if not b["provisional"]:
        M = axis_line(st); AX = np.round(T.to_mm(A, np.reshape(M, (-1, 2))).reshape(-1, 6), 3).tolist() if M else [[*p] * 3 for p in np.round(axis_ends(A, [(s["kind"], mm(s)) for s in S.values()]), 3).tolist()]
        add(LAYERS[1], "中軸線", "human" if M else "calc", curve(AX)[0] if M else [n[:2] for n in AX], pens["axis"]["w"])
    F0 = shape(c, S); free = {i for i, s in S.items() if s["kind"] not in TRACE_KINDS and not s.get("sec") and s.get("pen") != "broken" and outside(F0, mm(s)) and not touches(A, S, mm(s))}
    W, cuts, by = bundles(S, lambda s: ("t" if s["id"] in free else "o" if mm(s)[:, 0].mean() < 0 else "i", mm(s)), lambda side, x, z: np.ones(len(x), bool) if side == "t" else x <= .02 if side == "o" else x >= -.02, k, fat)
    for s in S.values():
        P = T.to_mm(A, s["px"]); nodes = np.round(T.to_mm(A, np.reshape(s["npx"], (-1, 3, 2))).reshape(-1, 6), 3).tolist() if s.get("npx") else None; kind = s["kind"]; side = "o" if P[:, 0].mean() < 0 else "i"
        name = TRACE_KINDS.get(kind) or KINDS[kind] + "・" + (SIDE[side] if s["id"] not in free else "試し"); L0 = LAYERS[-1] if s["id"] in free else layer_of(kind, side)
        if s.get("sec"): L0 = LAYERS[0]; name = TRACE_KINDS["outline"] if s.get("pen") == "outline" else name
        if s.get("made"): add(L0, name, "calc", P, fill=ink, id=s["id"]); continue
        if kind == "grain": add(L0, name, "human", id=s["id"], **grain_item(s, P, k, fat))
        elif kind in BUNDLE: add(L0, name, "human", P, fill="#000", id=s["id"], nodes=nodes, polys=W[s["id"]])
        else: add(L0, name, "human", P, max(s.get("pw", PEN[kind]), pens["outline"]["w"]) if kind == "section" else s.get("pw", PEN[kind]), cut_dash(s, P, k) if s.get("cut") and s.get("pen") == "hcut" else s.get("dd", DASH.get(kind)), ink if kind == "section" else False, s["id"], nodes)
    for q in out:      # 横線の切れ方（画面で、次の形を出すため）
        s = S.get(q["id"]) or {}
        if s.get("pen") in ("hsolid", "hcut"): M = row(S, q["id"], mm); q["hm"] = cut_mode(s) if M is None else cut_mode(dict(pen="hcut", cut=bool(M[2]), cuts=M[2]))
    for q in out: q.update({k: True for k in ("sec", "made") if S.get(q["id"], {}).get(k)}, **({"by": "mirror"} if S.get(q["id"], {}).get("by") == "mirror" else {}), pid=S.get(q["id"], {}).get("pen"), **({"gr": grain_of(S[q["id"]])} if S.get(q["id"], {}).get("kind") == "grain" else {}), **({"over": S[q["id"]].get("over", "none") if S[q["id"]]["kind"] not in BUNDLE else S[q["id"]].get("over", "side"), "gap": S[q["id"]].get("gap")} if q["id"] in S and can_cut(S[q["id"]]) else {}), **({"fade": S[q["id"]].get("fade", 50)} if S.get(q["id"], {}).get("kind") == "faint" else {}), **({"draft": True} if S.get(q["id"], {}).get("by") == "draft" else {}), **({"level": True} if S.get(q["id"], {}).get("by") == "level" else {}), **({"closed": True} if is_loop(S.get(q["id"], {}), q) else {}))
    meet(out, S, SEC_GAP * k); finish(out, S, pens["axis"]["w"] * k * fat); bite(out, S); sever(out, by, k); roughen(out, S, k); segment(out)
    for q in out:
        if q["layer"] == "中軸線": q.update(id="axis", nodes=AX)
        if q.get("made"): q.update(id=None)      # 縁の線から作った塗り。選ぶのは線のほう
    out.sort(key=lambda q: LAYERS.index(q["grp"])); kk = {} if b["provisional"] else TN.of_kick(out, curve, LN.part, kick_of(st, lambda o: T.to_mm(A, np.array(o["at"]))), lambda q: q["layer"] == "外形線"); K = None if b["provisional"] else FL.last(st); fills = FL.put(out, [[*p, v] for p, v in zip(T.to_mm(A, np.array(K["at"])).tolist(), K["color"])] if K and K["at"] else [], curve, LAYERS[0]); out.sort(key=lambda q: LAYERS.index(q["grp"])); return dict(fills=fills, turns=[] if b["provisional"] else TN.of_items(out, curve, lambda q: q["layer"] == "外形線"), kick=kk, pens=PN.table(c), case=c, base=b, area=[v.tolist() for v in F0], items=out, cuts=sorted(cuts), groups=play(st)[1], edge=dict(o=[], r=[], i=[]) if b["provisional"] else LV.edge(A, S, SEC_GAP * k), fields=fields(c), layers=layers(c), n=st["n"], total=len(st["ops"]))


def svg(case: Path, st, token) -> str:
    D = compose(case, st); c = D["case"]; S = replay(st)
    if D["base"]["provisional"]: raise ValueError("中軸線と縮尺を合わせてから書き出してください")
    D["items"] = [q for q in D["items"] if q["grp"] != LAYERS[-1]]; [q.update(id=None) for q in D["items"] if q["id"] == "axis"]; live = {q["id"] for q in D["items"]}     # 試し描きは書き出さない
    D["cuts"] = [q for q in D["cuts"] if q[0] in live and q[1] in live]; D["groups"] = [dict(g, members=[i for i in g["members"] if i in live]) for g in D["groups"]]
    P = np.vstack([np.array(p) for q in D["items"] for p in (q["polys"] if q.get("polys") is not None else [q["pts"]])])
    hw = max(float(np.abs(P[:, 0]).max()), 50) + 10; top = float(P[:, 1].max()) + 18; bot = float(P[:, 1].min()) - 28; W, Ht = 2 * hw, top - bot; esc = lambda t: html.escape(str(t), quote=True)
    def path(q):
        if q.get("kick"): return path({**q, "segs": None, **q["kick"], "kick": None})
        if q.get("segs") is not None: return "".join(path(dict(q, segs=None, closed=False, **({"nodes": p} if len(p[0]) == 6 else {"nodes": None, "pts": p}))) for p in q["segs"])
        if q.get("polys") is not None: return "".join("M" + "L".join(f"{x + hw:.3f},{top - z:.3f}" for x, z in p) + "Z" for p in q["polys"])
        if q.get("nodes"):
            N = [[v + hw if i % 2 == 0 else top - v for i, v in enumerate(n)] for n in q["nodes"]]
            return "M%.3f,%.3f" % tuple(N[0][:2]) + "".join("C%.3f,%.3f %.3f,%.3f %.3f,%.3f" % (*a[4:6], *n[2:4], *n[:2]) for a, n in zip(N[:-1], N[1:])) + ("Z" if q["fill"] or q.get("closed") else "")
        return "M" + "L".join(f"{x + hw:.3f},{top - z:.3f}" for x, z in q["pts"]) + ("Z" if q["fill"] or q.get("closed") else "")
    groups, seen, lines = {}, {}, []; pens = {p["id"]: p for p in PN.table(c)}; picked = {i: {"pickup": "picked", "follow": "followed", "draft": "drafted", "mirror": "mirrored"}.get(s.get("by"), "") for i, s in S.items()}; names = {i: PN.dress(pens, s).get("label") for i, s in S.items()}; heads = {i: s.get("head", "start") for i, s in S.items() if s["kind"] == "faint"}     # かすれ線の太い側（start＝引き始め）
    for q in D["items"]:
        if q["id"]:
            t = q["id"]; i = seen[t] = seen.get(t, 0) + 1; q["xid"] = t + (f"n{i}" if i > 1 else ""); q["pen"] = names.get(q["id"]); lines.append((q["xid"], q["pen"] or q["layer"].split("・")[0], "outside" if q["layer"].endswith(SIDE["o"]) else "inside" if q["layer"].endswith(SIDE["i"]) else "", R.angle(np.array(q["pts"])[[0, len(q["pts"]) // 2 if q["layer"].startswith("砂粒") else -1]]), heads.get(q["id"], ""), picked.get(q["id"], "")))
    for q in D["items"]: groups.setdefault(q["grp"], []).append(q)
    o = ['<?xml version="1.0" encoding="UTF-8"?>', f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="{W:.3f}mm" height="{Ht:.3f}mm" viewBox="0 0 {W:.3f} {Ht:.3f}">', f'<title>{esc(c["name"])}　実寸（1:1）・掲載 1:{c["scale"]:g} 用の太さ</title>', "<desc>図の 1 単位は実物の 1 mm。寸法・資料の説明・線の種類と引いた向きは metadata にある。大きさを変えたときは「縮尺（10 cm）」の目印から戻せる。</desc>", R.metadata(c, lines, D["cuts"], D["groups"], token)]
    def layer(i, name, body): o.append(f'<g id="layer{i}" inkscape:groupmode="layer" inkscape:label="{esc(name)}" stroke-linecap="round" stroke-linejoin="round">'); o.extend(body); o.append("</g>")
    for i, (name, Q) in enumerate(groups.items(), 1):
        layer(i, name, [f'<path {"id=" + chr(34) + esc(q["xid"]) + chr(34) + " " if q["id"] else ""}{"inkscape:label=" + chr(34) + esc(q["pen"]) + chr(34) + " " if q.get("pen") else ""}class="{"calc" if q["who"] == "calc" else "human"}" d="{path(q)}" fill="{q["fill"] or "none"}" ' + (f'stroke="#000" stroke-width="{q["w"]}"' if q["w"] else 'stroke="none"') + (f' stroke-dasharray="{" ".join(map(str, q["dash"]))}"' if q["dash"] else "") + "/>" for q in Q])
    y = Ht - 14; x = hw - 50
    layer(90, "縮尺（10 cm）", [f'<path id="{R.MARK}{token}" d="M{x:.3f},{y:.3f}h100M{x:.3f},{y - 2:.3f}v4M{x + 50:.3f},{y - 2:.3f}v4M{x + 100:.3f},{y - 2:.3f}v4" fill="none" stroke="#000" stroke-width="0.4"/>', f'<text x="{x:.3f}" y="{y + 7:.3f}" font-size="4">0</text>', f'<text x="{x + 94:.3f}" y="{y + 7:.3f}" font-size="4">10 cm</text>'])
    wait = sum(s.get("by") == "draft" and i in live for i, s in S.items()); layer(91, "注記（掲載時は消す）", [f'<text x="3" y="4.5" font-size="3">{esc(c["name"])}　実測図からのトレース　合わせの版 {esc(c["current"])}　掲載 1/{c["scale"]:g} 用の線の太さ</text>', f'<text x="3" y="8.5" font-size="3">原図：{esc(c["origin"])}</text>', f'<text x="3" y="12.5" font-size="3">照合番号 {token}</text>', *([f'<text x="3" y="16.5" font-size="3">自動の下書きのまま、確かめていない線が {wait} 本あります</text>'] if wait else []), *([f'<text x="3" y="{20.5 if wait else 16.5}" font-size="3">左の外形線は、断面の外側の線を中軸線で反転して復元したものです</text>'] if any(s.get("by") == "mirror" and i in live for i, s in S.items()) else [])])
    return "\n".join(o + ["</svg>", ""])
