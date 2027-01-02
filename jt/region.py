"""自動の下書きの、断面と外形線の見つけ方。線をたどるのでなく、線で囲まれた面と、いちばん外側の線から決める。

断面＝右側で、線に囲まれた細長い面。毛羽は面を作らないので、影響しない。
外形線＝断面の外側を左右に返した所を道しるべにして、左側の鉛筆の線を近道でたどったもの。道しるべは通る所の目安だけで、形は写さない。
長さの単位は mm（実物の寸法）。"""
from __future__ import annotations

import heapq

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from . import fill, sketch
from . import trace_case as T

PX = sketch.PX
CLOSE = (.3, .5, .75, 1.0, 1.4)      # 線の切れ目は、この幅の 2 倍まで閉じているとみる。小さいほうから試す
WIDE = .1           # 囲む広さにかける重み（厚みの薄い面を選ぶ）
STEP = 2            # 外形線をたどる目の細かさ（拾うときの画素の何個分か）


class Sheet:
    """鉛筆の濃さの絵と、図の mm との行き来。"""
    def __init__(self, case, c):
        A = c["axes"][c["current"]]; w, h = c["size"]; q = T.to_mm(A, [[1, 1], [w - 1, 1], [w - 1, h - 1], [1, h - 1]]); self.lo, self.hi = q.min(0) - 2, q.max(0) + 2
        p = sketch.patch(case, A, self.lo, self.hi); self.ink = p; R, _ = sketch.ridge(p, PX); self.Z = R / max(float(np.median(np.abs(R - np.median(R)))) * 1.48, sketch.FLOOR) / 3.5

    def px(self, P): P = np.asarray(P, float); return np.c_[(P[:, 0] - self.lo[0]) * PX, (self.hi[1] - P[:, 1]) * PX]
    def mm(self, Q): Q = np.asarray(Q, float); return np.c_[self.lo[0] + Q[:, 0] / PX, self.hi[1] - Q[:, 1] / PX]
    def dark(self, P): Q = self.px(P); return nd.map_coordinates(nd.maximum_filter(self.Z, 5), [Q[:, 1], Q[:, 0]], order=0, mode="nearest")


def even(P, step=.1):
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; keep = np.r_[True, np.diff(l) > 1e-9]; P, l = P[keep], l[keep]; s = np.linspace(0, l[-1], max(int(l[-1] / step), 4) + 1); return np.c_[np.interp(s, l, P[:, 0]), np.interp(s, l, P[:, 1])]


def snug(S, P, sway=1.2):
    """点の並びを、鉛筆の線の真ん中へ寄せる。毛羽の根元に引かれて折れないよう、寄せる量は前後 sway mm の中央値で決める。"""
    F = S.px(even(P, 1 / PX)); s = .35 * PX; Q = np.c_[tuple(nd.gaussian_filter1d(F[:, k], s, mode="nearest") for k in (0, 1))]; Q[0], Q[-1] = F[0], F[-1]; v = np.gradient(Q, axis=0); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9; n = np.c_[-v[:, 1], v[:, 0]]; o = np.arange(-3, 3.1, .5) * PX / 8; V = np.stack([nd.map_coordinates(S.Z, [Q[:, 1] + k * n[:, 1], Q[:, 0] + k * n[:, 0]], order=1, mode="nearest") for k in o])
    W = np.clip(V - V.max(0) * .5, 0, None); d = (W * o[:, None]).sum(0) / (W.sum(0) + 1e-9); return S.mm(Q + n * nd.gaussian_filter1d(nd.median_filter(d, int(sway * PX) | 1, mode="nearest"), .2 * PX, mode="nearest")[:, None])


def dotted(S, M, H):
    """欠けた口縁・裾の補い。断面の外側の線 M（口縁・裾の側から）の続きに並ぶ、鉛筆の小さな点々を、口縁・裾の線の高さ（H のどれか）までたどる。
    点が 3 つより少ない・間が空きすぎる・続いた線になっている所は、補いとみない。戻り値＝割れ口の角から口縁・裾までの点の並び。無ければ None。"""
    L, n = nd.label(S.ink > .2, np.ones((3, 3))); B = []
    for i, b in enumerate(nd.find_objects(L), 1):
        h, w = (b[0].stop - b[0].start) / PX, (b[1].stop - b[1].start) / PX
        if max(h, w) > 1.1: continue
        m = L[b] == i
        if S.ink[b][m].max() > 1: y, x = nd.center_of_mass(m); B.append(S.mm([[x + b[1].start, y + b[0].start]])[0])
    if len(B) < 3: return None
    B = np.array(B); a = M[0]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(M, axis=0), axis=1))]; u = a - M[min(int(np.searchsorted(l, 5)), len(M) - 1)]; u = u / (np.hypot(*u) + 1e-9); best = None; t = np.linspace(0, 1, 120)
    for z in H:
        if not 1.5 < abs(z - a[1]) < 25 or (z - a[1]) * u[1] <= 0: continue
        for x in np.arange(a[0] - 20, a[0] + 20, .25):
            v = np.array([x, z]) - a; d = float(np.hypot(*v))
            if x < 3 or v @ u < .75 * d: continue      # 断面の続きの向きから、大きく曲がらない
            for bow in np.arange(-.06, .061, .02) * d:
                Q = a + t[:, None] * v + (4 * bow * t * (1 - t))[:, None] * np.array([-v[1], v[0]]) / d; D = np.linalg.norm(B[:, None] - Q[None], axis=-1); k = D.argmin(1); on = (D.min(1) < .35) & (k > 2) & (k < 117)
                if on.sum() < 3: continue
                s = np.sort(t[k[on]]) * d; gap = np.diff(np.r_[0, s, d]).max(); q = S.px(Q); full = float((nd.map_coordinates(nd.maximum_filter(S.ink, 3), [q[:, 1], q[:, 0]], order=0, mode="nearest") > .5).mean())
                if gap > 3 or full > .6: continue
                c = on.sum() - 2 * D.min(1)[on].mean() - 2 * abs(bow) / d
                if best is None or c > best[0]: best = (c, Q)
    return None if best is None else best[1]


def dashed(S, a, b):
    """割れて途切れた底（頂）の補い。左の外形線の端 a と、右の断面の割れ口の角 b の間に、鉛筆の短い横線が並んでいれば、そこを通る緩い曲線の高さの式（x → z）を返す。
    左右のどちらにも短い線が 2 つ以上あり、間が空きすぎず、続いた線でもないときだけ。無ければ None。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a[0] > -3 or b[0] < 3 or abs(b[1] - a[1]) > .08 * (b[0] - a[0]) + .5: return None
    base = lambda x: np.interp(x, [a[0], b[0]], [a[1], b[1]]); arch = lambda x: 4 * (x - a[0]) * (b[0] - x) / (b[0] - a[0]) ** 2
    L, n = nd.label(S.ink > .3, np.ones((3, 3))); R = []
    for i, k in enumerate(nd.find_objects(L), 1):
        h, w = (k[0].stop - k[0].start) / PX, (k[1].stop - k[1].start) / PX
        if not (.35 < w < 4 and h < .7 and w > 1.5 * h): continue
        m = L[k] == i; y, x = nd.center_of_mass(m); q = S.mm([[x + k[1].start, y + k[0].start]])[0]
        if a[0] + .5 < q[0] - w / 2 and q[0] + w / 2 < b[0] - .5 and S.ink[k][m].max() > .6 and abs(q[1] - base(q[0])) < 1: R.append((q[0] - w / 2, q[0] + w / 2, q[1] - base(q[0])))
    if len(R) < 4: return None
    f = np.array([arch((u + v) / 2) for u, v, _ in R]); k = float(f @ [q[2] for q in R] / (f @ f)); R = sorted(q for q, g in zip(R, f) if abs(q[2] - k * g) < .5); E = [a[0], *(v for q in R for v in q[:2]), b[0]]
    good = sum(q[1] < 0 for q in R) > 1 and sum(q[0] > 0 for q in R) > 1 and max(v - u for u, v in zip(E[::2], E[1::2])) < 12 and sum(q[1] - q[0] for q in R) < .6 * (b[0] - a[0])
    return (lambda x: base(x) + k * arch(x)) if good else None


def rings(G):
    """図の一部を囲む丸い印（円に乗る線が、合わせて 1 周の 3/4 より長いもの）。線の番号の集まりを返す。"""
    def fit(P): A = np.c_[2 * P, np.ones(len(P))]; x = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]; return x[:2], float(np.sqrt(max(x[2] + x[0] ** 2 + x[1] ** 2, 0)))
    out = set()
    for i, g in sorted(enumerate(G), key=lambda q: -q[1].len):
        if i in out or g.straight or g.len < 5: continue
        o, r = fit(g.P)
        for _ in range(3):
            if not 3 < r < 20: break
            I = [j for j, q in enumerate(G) if np.mean(np.abs(np.linalg.norm(q.P - o, axis=1) - r) < .1 * r + .3) > .8]
            if not I: break
            o, r = fit(np.vstack([G[j].P for j in I]))
        else:
            if I and len(set((np.degrees(np.arctan2(*(np.vstack([G[j].P for j in I]) - o).T)) // 10).astype(int))) > 27: out |= set(I)
    return out


def erase(S, G, I):
    """番号 I の線を、濃さの絵から消す。ほかの線と交わる所は残す。"""
    def draw(L, w):
        im = Image.new("1", S.Z.shape[::-1]); d = ImageDraw.Draw(im)
        for g in L: d.line([tuple(q) for q in S.px(g.P).tolist()], fill=1, width=w)
        return np.array(im)
    if I: S.Z = np.where(draw([G[i] for i in I], 9) & ~draw([g for i, g in enumerate(G) if i not in I], 5), 0, S.Z)


def flatline(S, z, a, b, near=1.6, lean=.03):
    """高さ z の近くで、x が a から b まで続く、ほぼ水平な薄い線。方眼の線に重ねて引いた口縁・裾の線は、方眼を除いた後に薄く残る。→ (高さの式 [傾き, 切片], はっきりさ)。"""
    x = np.linspace(a, b, 240); best = None; U = nd.maximum_filter(np.minimum(S.Z, 3), (3, 3))
    for k in np.arange(-lean, lean + 1e-9, .005):
        for dz in np.arange(-near, near + .01, .1):
            Q = S.px(np.c_[x, z + dz + k * (x - a)]); v = nd.map_coordinates(U, [Q[:, 1], Q[:, 0]], order=0, mode="nearest"); s = float(np.median(v) + .5 * v.mean()) - .1 * abs(dz) - .1 * abs(k) * (b - a)
            if best is None or s > best[1]: best = ([float(k), float(z + dz - k * a)], s, float(np.median(v)))
    return best[0], best[2]


def worth(S, P, mid): return np.clip(2.2 * S.dark(P) / mid - 1.2, -1, 1)


def _edge(S, M):
    """面 M の外の縁（mm）。細い切れ込み（中へ入った毛羽）は埋める。"""
    k = int(round(.5 * PX)); y, x = np.mgrid[-k:k + 1, -k:k + 1]; M = nd.binary_closing(np.pad(M, k + 2), x * x + y * y <= k * k)[k + 1:-k - 1, k + 1:-k - 1]; M = nd.binary_fill_holes(nd.binary_dilation(M)); L = fill._loops(M)
    return S.mm(max(L, key=len)[:, ::-1] - 1.5)


def _grow(L, W):
    """面を、線の際まで広げ戻す。線の切れ目では、両側から同じ速さで広がって出会う。"""
    B = L.copy()
    for k in range(int(3 * PX)):
        free = (B == 0) & ~W; N = nd.grey_dilation(B, footprint=np.ones((3, 3)) if k % 2 else nd.generate_binary_structure(2, 1)); new = free & (N > 0)
        if not new.any(): break
        B[new] = N[new]
    return B


def _weak(z, top): return len(z) > 3 and float(np.median(z)) < top


def section(S, G, mid):
    """断面の面の縁（mm の点の並び。閉じた輪で、始めの点は繰り返さない）と、その良さ。見つからなければ None。"""
    h, w = S.Z.shape; im = Image.new("1", (w, h)); d = ImageDraw.Draw(im)
    for g in G: d.line([tuple(q) for q in S.px(g.P).tolist()], fill=1)
    W = np.array(im); on = sketch.strong(S.Z * 3.5, np.ones((h, w), bool), PX); row = nd.binary_dilation(nd.binary_opening(on, np.ones((1, int(1.2 * PX)))), np.ones((3, 1))); J, n = nd.label(nd.binary_closing(np.pad(row, 50), np.ones((1, int(6 * PX))))[50:-50, 50:-50])
    for i, b in enumerate(nd.find_objects(J), 1):      # 切れ切れの水平な線は、つながっているとみる（方眼の線に重ねて引いた線）
        m = J[b] == i; c = m.any(0); W[b] |= sketch.thin(m) if c.sum() > 8 * PX and (row[b] & m).any(0).sum() > .5 * c.sum() else False
    bar = nd.binary_opening(on, np.ones((int(2.5 * PX), 1))); on &= ~nd.binary_dilation(bar, np.ones((3, 5))); on &= nd.distance_transform_edt(~W) > .6 * PX; W |= sketch.thin(on)      # 線として拾えなかった切れ端も足す。縦に長いものは方眼の目の残りとみて除く
    x0 = int(round(-S.lo[0] * PX)); Zm = nd.maximum_filter(S.Z, 3); W[:, max(x0 - 1, 0):x0 + 1] = True; D = nd.distance_transform_edt(~W) / PX; best = None
    for r in CLOSE:
        L, n = nd.label(D > r)
        if n < 2: continue
        B = _grow(L, W); out = set(np.unique(np.r_[L[0], L[-1], L[:, 0], L[:, -1]])); box = nd.find_objects(B); size = np.bincount(B.ravel(), minlength=n + 1) / PX ** 2; C = []

        def rate(ids):
            b = [box[i - 1] for i in ids]; a, z, e, f = min(q[0].start for q in b), max(q[0].stop for q in b), min(q[1].start for q in b), max(q[1].stop for q in b); a, e = max(a - 4, 0), max(e - 4, 0); M = np.isin(B[a:z + 4, e:f + 4], ids)
            if len(ids) > 1: M = nd.binary_closing(np.pad(M, 3), np.ones((3, 3)), iterations=2)[3:-3, 3:-3]      # 間の線を埋めて 1 つの面にする
            P = _edge(S, M) + [e / PX, -a / PX]; l = float(np.linalg.norm(np.diff(P[::4], axis=0), axis=1).sum()); A = float(M.sum()) / PX ** 2; k = worth(S, P[::4], mid); off = np.abs(P[::4, 0]) > .6
            return (float(k[off].mean() * l * off.mean()) - WIDE * A if off.any() else -99, P, A, l)
        for i in range(1, n + 1):
            if i in out or size[i] < 15 or box[i - 1] is None or box[i - 1][1].start < x0 - 2: continue
            C.append((*rate([i]), [i]))
        C = sorted((q for q in C if q[0] > 0), key=lambda q: -q[0])[:4]
        for q in C:
            for _ in range(6):      # 丸い囲みの線や毛羽で分かれた続きの面を足す。足して良くなるときだけ
                I = q[4]; y, x = box[I[0] - 1]; M = np.isin(B, I); N = set(np.unique(B[nd.binary_dilation(M, iterations=4)])) - {0} - set(I) - out; N = {j for j in N if size[j] > .5 and _weak(Zm[nd.binary_dilation(M, iterations=3) & nd.binary_dilation(B == j, iterations=3) & W], .6 * mid)}; T_ = [(*rate(I + [j]), I + [j]) for j in N if size[j] > .5 and box[j - 1][1].start >= x0 - 2]; T_ = [t for t in T_ if t[0] > q[0] + 1]
                if not T_: break
                q = max(T_, key=lambda t: t[0])
            s, P, A, l, I = q
            if l > 30 and 1 < 2 * A / l < 25 and min(np.ptp(P, 0)) > 5 and (best is None or s > best[0] + .03 * abs(best[0])): best = (s, P); keep = (B, box, size, out, q)
    if best is None: return None
    B, box, size, out, q = keep
    for _ in range(3):      # 囲みの線が濃くて分かれた続き。断面の本体を選び終えてから、同じ厚みの面が端どうしでつながるときだけ足す
        I = q[4]; M = np.isin(B, I); T_ = []
        for j in set(np.unique(B[nd.binary_dilation(M, iterations=4)])) - {0} - set(I) - out:
            if size[j] < 10 or box[j - 1][1].start < x0 - 2: continue
            e = np.argwhere(nd.binary_dilation(M, iterations=3) & nd.binary_dilation(B == j, iterations=3) & W); o = rate([j]); t = (*rate(I + [j]), I + [j]); thick = [2 * v[2] / v[3] for v in (q, o, t)]
            if len(e) and np.hypot(*np.ptp(e, axis=0)) / PX < 1.6 * thick[0] and o[0] > 10 and t[0] > q[0] + .6 * o[0] and max(thick[:2]) < 1.8 * min(thick[:2]) and thick[2] < 1.12 * max(thick[:2]): T_.append(t)
        if not T_: break
        q = max(T_, key=lambda t: t[0]); best = (q[0], q[1])
    P = best[1]; P = P[:-1] if np.hypot(*(P[0] - P[-1])) < .05 else P; i = int(np.abs(P[:, 0]).argmin()); P = np.roll(P, -i, 0); Q = snug(S, np.vstack([P, P[:1]])); R = even(np.vstack([P, P[:1]]), 1 / PX); at = R[:, 0] < .6; Q = Q if len(Q) == len(R) else R; Q[at] = np.c_[np.zeros(at.sum()), R[at, 1]] if at.sum() > 8 else Q[at]; return Q[:-1], best[0]


def follow(S, M, mid, rim=None, far=13.0):
    """左側の鉛筆の線を、道しるべ M（口縁・裾の端から、中軸線の側の端まで）に沿って近道でたどる。rim＝口縁（裾）の線の高さ。→ 点の並び（mm）。"""
    f = PX / STEP; Z = nd.maximum_filter(S.Z, STEP + 1)[::STEP, ::STEP]; h, w = Z.shape; x = S.lo[0] + np.arange(w) * STEP / PX; z = S.hi[1] - np.arange(h) * STEP / PX; from scipy.spatial import cKDTree
    M = even(M, .2); X, Y = np.meshgrid(x, z); d, near = cKDTree(M).query(np.c_[X.ravel(), Y.ravel()]); d = d.reshape(h, w); near = near.reshape(h, w); ok = (d < far) & (X < .3); ink = np.clip(2.5 * Z / min(mid, 5) - .4, 0, 1); C = (.12 + 1.5 * (1 - ink)) / f * (1 + np.clip(d - 1, 0, None) * .22)
    n = len(M); last = n - 1; ends = M[-1]; on_axis = abs(ends[0]) < 1.5; s0 = np.hypot(X - M[0, 0], Y - M[0, 1]); start = ok & (s0 < 4.5) & (ink > .5)
    if not start.any(): return None
    s0 = np.abs(X - M[0, 0]) + 5 * np.abs(Y - (M[0, 1] if rim is None else rim))      # 口縁の高さから始める（毛羽の先や、途中の高さから始めない）
    goal = ok & (np.abs(X) < .4) & (np.abs(Y - ends[1]) < 6) if on_axis else ok & (np.hypot(X - ends[0], Y - ends[1]) < 4.5) & (ink > .5)
    if not goal.any(): return None
    V = np.full((h, w), np.inf); back = {}; H = []
    for r, c in zip(*np.nonzero(start)): V[r, c] = .25 * s0[r, c]; H.append((V[r, c], r, c))
    heapq.heapify(H); E = None; tail = .25 * np.hypot(X - ends[0], Y - ends[1]) if not on_axis else .5 * np.abs(Y - ends[1]); bound = np.inf
    while H:
        v, r, c = heapq.heappop(H)
        if v > V[r, c]: continue
        if v >= bound: break
        if goal[r, c] and v + tail[r, c] < bound: bound = v + tail[r, c]; E = (r, c)
        for a, b, k in ((-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)):
            i, j = r + a, c + b
            if 0 <= i < h and 0 <= j < w and ok[i, j]:
                t = v + k * (C[r, c] + C[i, j]) / 2
                if t < V[i, j] - 1e-9: V[i, j] = t; back[i, j] = (r, c); heapq.heappush(H, (t, i, j))
    if E is None: return None
    W = [E]
    while W[-1] in back: W.append(back[W[-1]])
    Q = np.array(W[::-1], float); P = np.c_[S.lo[0] + Q[:, 1] * STEP / PX, S.hi[1] - Q[:, 0] * STEP / PX]; return P


def parts(S, P, mid, blank=1.5):
    """たどった道を、鉛筆の線のある所だけに分ける。線の無い所が blank より長ければ、そこで切る。"""
    P = even(P, .1); on = S.dark(P) > .3 * mid; out = []; i = 0; n = len(P); k = int(blank / .1)
    gap = nd.binary_closing(np.pad(on, k), np.ones(k + 1))[k:-k]; L, m = nd.label(gap)
    for j in range(1, m + 1):
        q = np.flatnonzero((L == j) & on)
        if len(q) and (q[-1] - q[0]) * .1 > 3: out.append(snug(S, P[q[0]:q[-1] + 1]))
    return out
