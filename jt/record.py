"""図の寸法と説明を SVG に文字で残し、ドロー系ソフトから戻った図の寸法を確かめて戻す。

書誌は Dublin Core（rdf / dc）、観察は size・fabric・color・location・layer・shape・technique・note の名前で残す。
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as E

import numpy as np

SVG, RDF, DC, INK, OWN = "http://www.w3.org/2000/svg", "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://purl.org/dc/elements/1.1/", "http://www.inkscape.org/namespaces/inkscape", "urn:x-jissokuzu:1"
for p, u in dict(rdf=RDF, dc=DC, inkscape=INK, js=OWN, xlink="http://www.w3.org/1999/xlink").items(): E.register_namespace(p, u)
E.register_namespace("", SVG)
BOOK = dict(title="資料名・番号", source="出典（報告書・データ）", creator="作図者", publisher="発行・所蔵", date="作図した日", coverage="遺跡名・所在地", rights="利用条件")
LOOK = dict(location="出土位置", layer="層位", fabric="胎土", outside="色調・外面", section="色調・断面", inside="色調・内面", shape="形態", technique="技法", note="備考")
SIZE = dict(rim_diameter="口径（cm）", height="器高（cm）")     # 人が入れる
MARK = "scale10cm"         # 10 cm の目印の id。ソフトを通っても残りやすいよう英数字だけにする
BAR = np.array([[0, 0], [100, 0], [0, -2], [0, 2], [50, -2], [50, 2], [100, -2], [100, 2]], float)


def clean(j):
    out = {}
    for k in [*BOOK, *LOOK, *SIZE]:
        v = str(j.get(k, "")).strip()[:2000]; v = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)
        if not v: continue
        if k in SIZE:
            try: v = "%g" % float(v)
            except ValueError: raise ValueError(SIZE[k] + "は数字で入れてください")
            if not 0 < float(v) < 300: raise ValueError(SIZE[k] + "の値が違います")
        out[k] = v
    return out


def angle(P):
    """引いた向き（図の上で、右が 0 度・上が 90 度）。"""
    v = np.subtract(P[-1], P[0]); return round(float(np.degrees(np.arctan2(v[1], v[0]))) % 360, 1)


def metadata(c, lines, cuts, groups, token):
    I = c.get("info", {}); esc = lambda t: html.escape(str(t), quote=True); o = ['<metadata>', f'<rdf:RDF xmlns:rdf="{RDF}" xmlns:dc="{DC}"><rdf:Description rdf:about="">']
    B = dict(I); B.setdefault("title", c["name"])
    if c.get("origin"): B.setdefault("source", c["origin"])
    o += [f"<dc:{k}>{esc(B[k])}</dc:{k}>" for k in BOOK if B.get(k)] + ["<dc:format>image/svg+xml</dc:format><dc:language>ja</dc:language>", f"<dc:identifier>{token}</dc:identifier>", "</rdf:Description></rdf:RDF>", f'<js:record xmlns:js="{OWN}">']
    o.append(f'<js:drawing unit="mm" mm_per_unit="1" print_scale="1:{c["scale"]:g}" version="{esc(c["current"])}" from="image"/>')
    S = {k: float(I[k]) * 10 for k in SIZE if k in I}
    if S: o.append(f'<js:size unit="mm" by="entered">' + "".join(f"<js:{k}>{v:.1f}</js:{k}>" for k, v in S.items()) + "</js:size>")
    col = "".join(f"<js:{k}>{esc(I[k])}</js:{k}>" for k in ("outside", "section", "inside") if I.get(k))
    for k in ("fabric", "color", "location", "layer", "shape", "technique", "note"):
        if k == "color": o += [f"<js:color>{col}</js:color>"] if col else []
        elif I.get(k): o.append(f"<js:{k}>{esc(I[k])}</js:{k}>")
    if lines: o.append('<js:lines angle="引いた向き。右が 0 度、上が 90 度" thick="かすれ線の太い側。start＝引き始め、end＝引き終わり" by="picked＝画像から計算で拾った候補を、人が採った線。followed＝その候補に沿って、人がなぞって引いた線。drafted＝自動の下書きのままで、人が確かめていない線。mirrored＝断面の外側の線を中軸線で反転して復元した線">' + "".join(f'<js:line ref="{i}" kind="{esc(k)}" side="{s}" angle="{a}"' + (f' thick="{t}"' if t else "") + (f' by="{p}"' if p else "") + "/>" for i, k, s, a, t, p in lines) + "</js:lines>")
    G = [g for g in groups if g["members"]]
    if G: o.append('<js:groups note="order は古い方から 1, 2, 3">' + "".join(f'<js:group id="{g["id"]}" name="{esc(g["name"])}" order="{n}">' + "".join(f'<js:member ref="{i}"/>' for i in g["members"]) + "</js:group>" for n, g in enumerate(G, 1)) + "</js:groups>")
    if cuts: o.append('<js:cuts note="newer の線が older の線を切る">' + "".join(f'<js:cut newer="{a}" older="{b}"/>' for a, b in cuts) + "</js:cuts>")
    return "\n".join(o + ["</js:record>", "</metadata>"])


def summary(m):
    """埋め込まれた情報を、画面に出す文字の並びにする。"""
    if m is None: return []
    names = {**BOOK, **LOOK, "rim_diameter": "口径", "height": "器高", "max_diameter": "最大径"}; out = []
    for e in m.iter():
        k = e.tag.split("}")[-1]
        if k in names and (e.text or "").strip(): out.append([names[k], f"{float(e.text) / 10:.1f} cm" if k in ("rim_diameter", "height", "max_diameter") else e.text.strip()])
    return out


def _matrix(t):
    M = np.eye(3)
    for f, a in re.findall(r"(\w+)\s*\(([^)]*)\)", t or ""):
        v = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", a)]; N = np.eye(3)
        if f == "matrix": N[:2] = np.array(v).reshape(3, 2).T
        elif f == "translate": N[:2, 2] = v[0], v[1] if len(v) > 1 else 0
        elif f == "scale": N[0, 0], N[1, 1] = v[0], v[-1]
        elif f == "rotate":
            q = np.radians(v[0]); N[:2, :2] = [[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]
            if len(v) == 3: p = np.array(v[1:]); N[:2, 2] = p - N[:2, :2] @ p
        elif f == "skewX": N[0, 1] = np.tan(np.radians(v[0]))
        elif f == "skewY": N[1, 0] = np.tan(np.radians(v[0]))
        M = M @ N
    return M


def _points(e):
    """線の端の点の並び（直線だけの目印を読むためのもの）。"""
    t = e.tag.split("}")[-1]; num = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"; g = lambda k: float(re.findall(num, e.get(k, "0"))[0])
    if t == "line": return [[g("x1"), g("y1")], [g("x2"), g("y2")]]
    if t in ("polyline", "polygon"): v = [float(x) for x in re.findall(num, e.get("points", ""))]; return np.reshape(v, (-1, 2)).tolist()
    if t != "path": return []
    P, p, s = [], np.zeros(2), np.zeros(2); size = dict(M=2, L=2, H=1, V=1, C=6, S=4, Q=4, T=2, A=7, Z=0)
    for c, a in re.findall(r"([a-zA-Z])([^a-zA-Z]*(?:[eE][-+]?\d+[^a-zA-Z]*)*)", e.get("d", "")):
        C = c.upper(); v = [float(x) for x in re.findall(num, a)]; n = size.get(C)
        if n is None: return []
        if not n: p = s.copy(); continue
        for i in range(0, len(v) - n + 1, n):
            w = v[i:i + n]; rel = p if c.islower() else np.zeros(2)
            p = np.array([w[0] + rel[0], p[1]]) if C == "H" else np.array([p[0], w[0] + rel[1]]) if C == "V" else np.array(w[-2:]) + rel
            if C == "M" and i == 0: s = p.copy()
            P.append(p.tolist())
    return P


def _bars(root):
    """10 cm の目印ごとに、図の単位での [横 100 mm・縦 100 mm] の長さと傾きを返す。"""
    G = {}
    def walk(e, M, key):
        M = M @ _matrix(e.get("transform")); i = e.get("id", ""); a = e.get("{%s}label" % INK, "")
        if MARK in i or MARK in a: key = key or i + "/" + a
        if key and (q := _points(e)): G.setdefault(key, []).extend((np.c_[np.array(q), np.ones(len(q))] @ M.T)[:, :2].tolist())
        for ch in e: walk(ch, M, key)
    walk(root, np.eye(3), None); out = []
    for P in G.values():
        P = np.array(P)
        if len(P) == 8:      # 点の並びが残っていれば、縦横の比と傾きまで分かる
            X, r, *_ = np.linalg.lstsq(np.c_[BAR, np.ones(8)], P, rcond=None); J = X[:2]
            if np.abs(np.c_[BAR, np.ones(8)] @ X - P).max() < .01 * np.linalg.norm(J[0]) * 100: out.append(dict(w=float(np.linalg.norm(J[0])), h=float(np.linalg.norm(J[1])), deg=float(np.degrees(np.arctan2(J[0, 1], J[0, 0]))))); continue
        if len(P) > 1:
            d = float(np.linalg.norm(P[:, None] - P[None], axis=2).max()); out.append(dict(w=d / 100, h=None, deg=None))
    return [b for b in out if b["w"] > 1e-6]


def restore(text, find):
    """戻ってきた SVG の寸法を 10 cm の目印から確かめ、実寸に戻した SVG を作る。find(照合番号)＝書き出したときの SVG の文字列か None。"""
    try: root = E.fromstring(text)
    except E.ParseError: raise ValueError("SVG として読めませんでした")
    if root.tag != "{%s}svg" % SVG: raise ValueError("SVG の図ではありません")
    B = _bars(root); tok = sorted(set(re.findall(r"J\d{14}[0-9a-f]{4}", text.decode("utf-8", "ignore")))); m = root.find(".//{%s}metadata" % SVG); had = m is not None and m.find(".//{%s}record" % OWN) is not None
    out = dict(tokens=tok, bars=len(B), had=had, svg=None)
    if not B: return dict(out, info=summary(m) if had else [], text="10 cm の目印が見つからないため、寸法を確かめられません。書き出した図の「縮尺（10 cm）」の層を残してください。")
    ws = np.array([b["w"] for b in B])
    if np.ptp(ws) > .005 * ws.mean(): return dict(out, info=summary(m) if had else [], text="縮尺の違う図が %d 点入っています。1 点ずつに分けると戻せます。" % len(B))
    b = B[0]
    if b["h"] and abs(b["h"] / b["w"] - 1) > .02: return dict(out, info=summary(m) if had else [], text="縦と横の比が変わっています（横 %.3f・縦 %.3f）。形がゆがんでいるので、戻しませんでした。" % (1, b["h"] / b["w"]))
    if m is not None and had: pass
    elif len(tok) == 1 and (src := find(tok[0])):
        m = E.fromstring(src).find("{%s}metadata" % SVG); root.insert(0, m)
    else: m = None
    num = lambda v: re.match(r"\s*([\d.]+)\s*([a-z%]*)", v or ""); vb = [float(x) for x in re.split(r"[\s,]+", root.get("viewBox", "").strip()) if x]
    if len(vb) != 4:
        w, h = num(root.get("width")), num(root.get("height"))
        if not w or not h or w[2] == "%": raise ValueError("図の大きさが書かれていないため、戻せません")
        u = {"mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96, "pt": 96 / 72}.get(w[2], 1); vb = [0, 0, float(w[1]) * u, float(h[1]) * u]; root.set("viewBox", "0 0 %.4f %.4f" % tuple(vb[2:]))
    old = root.get("width"); W = num(old); mm = {"mm": 1, "cm": 10, "in": 25.4, "pt": 25.4 / 72, "px": 25.4 / 96, "": 25.4 / 96}.get(W[2]) if W else None; was = float(W[1]) * mm / vb[2] * b["w"] if mm else None
    root.set("width", "%.3fmm" % (vb[2] / b["w"])); root.set("height", "%.3fmm" % (vb[3] / b["w"])); root.attrib.pop("preserveAspectRatio", None)
    if had and was and abs(was - 1) < 5e-4: return dict(out, was=was, info=summary(m), text="実寸のままです。文字情報も残っています。")
    if m is not None:
        for d in m.iter("{%s}drawing" % OWN): d.set("mm_per_unit", "%.8g" % (1 / b["w"]))
    return dict(out, was=was, info=summary(m), svg='<?xml version="1.0" encoding="UTF-8"?>\n' + E.tostring(root, encoding="unicode") + "\n",
                text=("読み込んだ図は実物の %.1f %% の大きさでした。" % (was * 100) if was else "") + "実寸に戻しました。" + ("" if had else "消えていた文字情報は、書き出したときの記録から戻しました。" if m is not None else "文字情報は見つかりませんでした。") + ("図は %.1f 度傾いています。" % abs(b["deg"]) if b["deg"] and abs(b["deg"]) > .05 else ""))
