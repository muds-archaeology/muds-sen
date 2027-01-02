"""この PC の中だけで動く、画面のためのサーバー。"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import APP_NAME, FULL_NAME, VERSION, ops, output, pens, record, shape, sketch, store
from . import drawing as D
from . import trace_case as T

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css"), "/icon.svg": ("icon.svg", "image/svg+xml")}
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
LIMIT = 300_000_000


class App:
    """資料の置き場と、画面からの頼みごと。"""

    def __init__(self, root: Path):
        self.root, self.lock = root, threading.RLock()
        root.mkdir(parents=True, exist_ok=True)

    def case(self, j): return ops.case_dir(self.root, j["id"])

    def view(self, case, bad=False): return dict(D.compose(case, ops.read(case)), rev=store.rev(case), **(dict(note="記録の一部が壊れていたので、1 つ前の記録で開きました。最後の操作を確かめてください") if bad else {}))

    def ready(self, j):
        case = self.case(j); c, b = D.load(case)
        if b.get("provisional"): raise ValueError("先に、中軸線と縮尺を合わせてください")
        return case, c

    # ---- 読む ----
    def about(self, j):
        """アプリの名前と、使う前の説明。"""
        return dict(app=APP_NAME, full=FULL_NAME, version=VERSION, notice=(HERE / "notice.txt").read_text(encoding="utf-8"), agreed=(self.root / "確認.json").exists())

    def agree(self, j):
        """はじめの説明を確かめたことを、この PC の中にだけ残す。"""
        ops.write(self.root / "確認.json", dict(version=VERSION, time=time.strftime("%Y-%m-%d %H:%M:%S"))); return {}

    def cases(self, j): return [p.name for p in sorted(self.root.iterdir()) if (p / "case.json").exists()]
    def list(self, j): return [ops.status(p) for p in sorted(self.root.iterdir()) if (p / "case.json").exists()]
    def open(self, j): case = self.case(j); bad = store.broken(case); ops.begin(self.root, case); return self.view(case, bad)
    def specs(self, j): F = pens.specs(self.root); return dict(specs=list(F["specs"]), first=F["first"])

    def propose(self, j):
        """方眼から、合わせの 4 点の案を作る。何も保存しない。"""
        case = self.case(j); c, _ = D.load(case); return dict(sketch.propose(case, c), ver=c["current"])

    def pickup(self, j):
        """囲んだ範囲の線を、候補として拾う。何も保存しない。"""
        case, c = self.ready(j); return dict(sketch.find(case, c, j["poly"]), ver=c["current"])

    def faint(self, j):
        """線の候補を、かすれ線にした形で返す。何も保存しない。"""
        c, _ = D.load(self.case(j)); return dict(shapes=D.faint_look(c, [(N, dict(ops.fade_of(j), seed=ops.seed_of(N))) for N in j["lines"][:800]]))

    # ---- 変える ----
    def new(self, j): return dict(id=T.create(self.root, str(j["name"]), str(j["origin"]), str(j["filename"]), j["data"]))
    def spec(self, j): F = ops.spec_file(self.root, j); return dict(specs=list(F["specs"]), first=F["first"])
    def op(self, j): case = self.case(j); ops.act(self.root, case, j); return self.view(case)

    def restore(self, j):
        """ドロー系ソフトから戻った SVG の寸法を確かめて、実寸に戻す。"""
        home = {}

        def find(tok):
            for p in sorted(self.root.glob("*/export/*.svg")):
                t = p.read_text(encoding="utf-8")
                if f"{record.MARK}{tok}" in t and "_実寸に戻した_" not in p.name: home["case"] = p.parent.parent; return t.encode()
        case = self.case(j); r = record.restore(base64.b64decode(j["data"], validate=True), find); [find(q) for q in r["tokens"][:1]]
        if r["svg"]:
            to = home.get("case", case); out = to / "export"; out.mkdir(exist_ok=True); p = out / f"{to.name}_実寸に戻した_{time.strftime('%Y%m%d-%H%M%S')}.svg"
            with open(p, "x", encoding="utf-8", newline="\n") as f: f.write(r["svg"])
            r["path"] = str(p)
        return {k: v for k, v in r.items() if k != "svg"}

    def export(self, j):
        """SVG は、いつも資料の export にも残す（縮尺を戻すときの照合のため）。前のファイルには重ねない。"""
        case, c = self.ready(j); out = case / "export"; to = output.folder(j.get("dir"), out); out.mkdir(exist_ok=True); token = "J" + time.strftime("%Y%m%d%H%M%S") + secrets.token_hex(2); t = D.svg(case, ops.read(case), token); S_ = ops.read(case); first = f"{case.name}_{time.strftime('%Y%m%d-%H%M%S')}" + ("_下書き未確認" if any(s.get("by") == "draft" for s in D.replay(S_).values()) else ""); p = out / (first + ".svg"); n = 1
        while p.exists() or (to / p.name).exists(): n += 1; p = out / f"{first}_{n}.svg"
        with open(p, "x", encoding="utf-8", newline="\n") as f: f.write(t)
        files = [str(p)] if to == out else []
        if j.get("svg", True) and to != out:
            with open(to / p.name, "x", encoding="utf-8", newline="\n") as f: f.write(t)
            files.append(str(to / p.name))
        return dict(path=str(p), files=files, stem=p.stem, dir=str(to), **(dict(svg=t, scale=c["scale"]) if j.get("image") else {}))

    def shapes(self, j):
        """形の比較に使う輪郭。この資料だけか、すべての資料をまとめて。"""
        if j.get("all"): L = [p for p in sorted(self.root.iterdir()) if (p / "case.json").exists() and not store.broken(p)]; home = self.root / "輪郭"
        else: L = [self.case(j)]; home = L[0] / "export"
        if not L: raise ValueError("資料がありません")
        return shape.export(L, [str(p) for p in j.get("parts", [])], output.folder(j.get("dir"), home))

    def export_image(self, j):
        case, c = self.ready(j); stem = str(j["stem"])
        if Path(stem).name != stem or not (case / "export" / f"{stem}.svg").is_file(): raise ValueError("もとの SVG が見つかりません")
        F, cm, px = output.images(j["png"], j["kinds"], int(j["dpi"]), output.folder(j.get("dir"), case / "export"), f"{stem}_{'実寸' if j.get('full') else '掲載1-%g' % c['scale']}_{int(j['dpi'])}dpi"); return dict(files=F, cm=cm, px=px)


CALLS = ("about", "agree", "cases", "list", "open", "specs", "propose", "pickup", "faint", "new", "spec", "op", "restore", "export", "export_image", "shapes")


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True


def handler(app: App, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "local", ""

        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            for key, value in (("Content-Type", kind + ("" if kind == "image/png" else "; charset=utf-8")), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("Content-Security-Policy", CSP),
                               ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer"), ("Cross-Origin-Resource-Policy", "same-origin")):
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def refuse(self, text="この PC の画面からだけ使えます", code=403):
            self.close_connection = True
            self.reply(dict(error=text), code=code)

        def mine(self):
            port = self.server.server_address[1]
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin in [f"http://{h}" for h in hosts])

        def known(self):
            return hmac.compare_digest(self.headers.get("X-Key", "").encode(), token.encode())

        def do_GET(self):
            url = urlparse(self.path)
            if not self.mine():
                return self.refuse()
            if url.path in FILES:
                name, kind = FILES[url.path]
                body = (WEB / name).read_bytes()
                return self.reply(body.replace(b"{{APP}}", APP_NAME.encode("utf-8")) if url.path == "/" else body, kind)
            if not self.known():
                return self.refuse("起動したときに開いた画面から使ってください")
            if url.path == "/api/image":
                try:
                    return self.reply((app.case(dict(id=parse_qs(url.query)["id"][0])) / "source" / "画面用.png").read_bytes(), "image/png")
                except (ValueError, KeyError):
                    pass
            self.refuse("見つかりません", 404)

        def do_POST(self):
            if not self.mine() or not self.known():
                return self.refuse("起動したときに開いた画面から使ってください")
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                size = -1
            if not 0 < size <= LIMIT or not self.headers.get("Content-Type", "").startswith("application/json"):
                return self.refuse("送られた形が違うか、大きすぎます（画像は 200 MB まで）", 400)
            name = urlparse(self.path).path.removeprefix("/api/")
            try:
                j = store.clean(json.loads(self.rfile.read(size)))
                if name == "pick_dir":                     # 窓を開いている間も、ほかの操作を止めない
                    return self.reply(dict(dir=output.ask(j.get("dir"))))
                if name not in CALLS:
                    return self.refuse("見つかりません", 404)
                with app.lock:
                    done = getattr(app, name)(j)
                self.reply(done)
            except store.Stale as e:
                self.reply(dict(error=str(e), stale=True), code=409)
            except (ValueError, KeyError, TypeError) as e:      # 日本語の文は、使う人に伝えるもの
                text = str(e) if type(e) is ValueError and any(ord(c) > 0x3000 for c in str(e)) else "送られた形が違います"
                if text != str(e):
                    traceback.print_exc()
                self.reply(dict(error=text), code=400)
            except Exception:                            # 中の事情（場所など）は画面に出さない
                traceback.print_exc()
                self.reply(dict(error="処理できませんでした。黒い窓に詳しい内容が出ています"), code=500)
    return Handler


def start(root: Path, port=8765, token=None):
    """空いているポートで始める。"""
    token = token or secrets.token_urlsafe(24)
    app = App(root)
    for p in [*range(port, port + 20), 0]:
        try:
            return Server(("127.0.0.1", p), handler(app, token)), token
        except OSError:
            continue
    raise SystemExit("空いているポートがありません")


def main():
    args = argparse.ArgumentParser(description=APP_NAME)
    args.add_argument("folder", nargs="?", default=str(HERE.parent / "資料"), help="資料を置くフォルダ")
    args.add_argument("--port", type=int, default=8765)
    args.add_argument("--no-open", action="store_true", help="ブラウザを開かない")
    a = args.parse_args()
    root = Path(a.folder)
    try: root.mkdir(parents=True, exist_ok=True); lock = store.hold(root)
    except OSError: raise SystemExit("資料を置くフォルダに書き込めません：%s\n書き込める場所に、アプリのフォルダごと移してください。" % root)
    if lock is None: raise SystemExit("この資料のフォルダは、もう開いています。すでに開いているブラウザの画面をお使いください。\n画面を閉じてしまったときは、先に開いた黒い窓を閉じてから、もう一度始めてください。")
    server, token = start(root, a.port)
    url = "http://127.0.0.1:%d/#%s" % (server.server_address[1], token)      # 合い言葉は # の後ろに置く
    print("%s を始めました。この窓を閉じると終わります。\n%s" % (APP_NAME, url), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
