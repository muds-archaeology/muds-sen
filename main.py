"""ここから始める。Python と部品がそろっているかを、先に確かめる。"""
import subprocess
import sys


def stop(text):
    print("\n" + text + "\n")
    sys.exit(1)


def ready():
    try:
        import numpy, scipy, PIL  # noqa: E401, F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        stop("Python が古いため動きません（いまは %d.%d）。3.11 以降を入れてから、もう一度始めてください。" % sys.version_info[:2])
    if not ready():
        print("\nはじめての起動です。動かすための部品（numpy・scipy・Pillow）が、まだ入っていません。")
        print("いま入れられます。このときだけネットが要ります（大きさは合わせて 200 MB ほど）。")
        try:
            yes = input("入れる場合は y を打って Enter を押してください：").strip().lower() in ("y", "yes", "ｙ")
        except EOFError:
            yes = False
        if not yes:
            stop("部品を入れずに終わります。")
        if subprocess.call([sys.executable, "-m", "pip", "install", "numpy>=2.0", "scipy>=1.13", "Pillow>=10.1"]) or not ready():
            stop("部品を入れられませんでした。ネットにつながっているか、職場のネットワークの制限がないかを確かめてください。")
    from jt.server import main
    main()
