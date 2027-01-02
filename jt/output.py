"""書き出し先のフォルダと、画像（TIFF・PNG・JPEG）での書き出し。

SVG を絵にするのは画面（ブラウザ）の側。ここでは、受け取った絵の余白を切り、白黒の濃淡にして、解像度の値を付けて保存する。前のファイルには上書きしない。
"""
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageOps

KINDS = {"tiff": ("tif", dict(format="TIFF", compression="tiff_lzw")), "png": ("png", dict(format="PNG", optimize=True)), "jpeg": ("jpg", dict(format="JPEG", quality=95, subsampling=0))}
DPI = (300, 600, 1200)
ASK = """
import json, sys
first = sys.argv[1]
if sys.platform == "win32":      # Windows の窓をじかに呼ぶ
    import ctypes
    from ctypes import wintypes as w
    U, S, O = ctypes.windll.user32, ctypes.windll.shell32, ctypes.windll.ole32
    CALL = ctypes.WINFUNCTYPE(ctypes.c_int, w.HWND, w.UINT, w.LPARAM, w.LPARAM)
    U.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPCWSTR]; U.SetWindowPos.argtypes = [w.HWND, w.HWND] + [ctypes.c_int] * 4 + [w.UINT]; U.SetForegroundWindow.argtypes = [w.HWND]
    def ready(h, m, a, b):
        if m == 1:
            U.SetWindowPos(h, w.HWND(-1), 0, 0, 0, 0, 3); U.SetForegroundWindow(h)
            if first: U.SendMessageW(h, 0x467, 1, first)
        return 0
    class Info(ctypes.Structure):
        _fields_ = [("owner", w.HWND), ("root", ctypes.c_void_p), ("name", w.LPWSTR), ("title", w.LPCWSTR), ("flags", w.UINT), ("call", CALL), ("param", w.LPARAM), ("image", ctypes.c_int)]
    O.OleInitialize(None); S.SHBrowseForFolderW.restype = ctypes.c_void_p; S.SHGetPathFromIDListEx.argtypes = [ctypes.c_void_p, w.LPWSTR, w.DWORD, ctypes.c_int]; O.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    name, path, keep = ctypes.create_unicode_buffer(260), ctypes.create_unicode_buffer(4096), CALL(ready)
    got = S.SHBrowseForFolderW(ctypes.byref(Info(None, None, ctypes.cast(name, w.LPWSTR), "書き出し先のフォルダを選ぶ", 0x51, keep, 0, 0)))
    if got: S.SHGetPathFromIDListEx(got, path, 4096, 0); O.CoTaskMemFree(got)
    print(json.dumps(path.value))
else:
    import tkinter
    from tkinter import filedialog
    r = tkinter.Tk(); r.withdraw(); r.attributes("-topmost", True)
    print(json.dumps(filedialog.askdirectory(parent=r, title="書き出し先のフォルダを選ぶ", initialdir=first or None, mustexist=True)))
"""


def folder(text, home):
    """書き出し先。空なら資料の export。無いフォルダは作らない（打ち間違いで別の場所にできるのを防ぐ）。"""
    t = str(text or "").strip().strip('"')
    if not t: home.mkdir(exist_ok=True); return home
    p = Path(t)
    if not p.is_absolute(): raise ValueError("書き出し先は、ドライブの名前から始まる形で指定してください")
    if not p.is_dir(): raise ValueError("書き出し先のフォルダが見つかりません：%s" % t)
    return p


def ask(first):
    """フォルダを選ぶ窓を出す。やめたときは空。"""
    t = str(first or "").strip().strip('"'); r = subprocess.run([sys.executable, "-X", "utf8", "-"], input=ASK.replace("sys.argv[1]", json.dumps(str(Path(t)) if t and Path(t).is_dir() else "")), capture_output=True, text=True, encoding="utf-8", timeout=600)
    if r.returncode: raise ValueError("フォルダを選ぶ窓を出せませんでした。フォルダの場所を欄に貼り付けてください")
    p = json.loads(r.stdout.strip().splitlines()[-1]); return str(Path(p)) if p else ""


def images(png, kinds, dpi, to, stem):
    """絵（PNG）→ 選んだ形式のファイル。まわりの余白は 2 mm 残して切る。"""
    kinds = [k for k in KINDS if k in kinds]
    if not kinds: raise ValueError("画像の形式を選んでください")
    if dpi not in DPI: raise ValueError("解像度の指定が違います")
    im = Image.open(io.BytesIO(base64.b64decode(png, validate=True))); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA")).convert("L"); box = ImageOps.invert(im).getbbox()
    if not box: raise ValueError("図が空です")
    m = round(2 / 25.4 * dpi); im = ImageOps.expand(im.crop(box), m, 255); out = []
    for k in kinds:
        e, o = KINDS[k]; p = to / f"{stem}.{e}"
        with open(p, "xb") as f: im.save(f, dpi=(dpi, dpi), **o)
        out.append(str(p))
    return out, [round(v / dpi * 2.54, 2) for v in im.size], im.size
