"""ColorCal 전용 창 실행기 — 브라우저 없이 일반 프로그램 창으로 앱을 연다.

실행: 바탕화면 'ColorCal' 아이콘 또는 ColorCal.bat 더블클릭
다른 Streamlit 앱도 같은 방식으로 연다: desktop.py --app ../leafseg/label_app.py --title "잎 라벨링"
창을 닫으면 내부 서버도 함께 종료된다. 서버는 이 PC(127.0.0.1)에서만 접속된다.
"""
import argparse
import atexit
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import webview

APP_DIR = Path(__file__).resolve().parent
LOG = APP_DIR / "logs" / "desktop.log"

SPLASH = """<html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
font-family:'Malgun Gothic',sans-serif;background:#0e1117;color:#e6e6e6"><div style="text-align:center">
<div style="font-size:28px;margin-bottom:10px">{name}</div><div style="opacity:.7">불러오는 중…</div>
</div></body></html>"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port, app, log_path):
    log_path.parent.mkdir(exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")
    py = [sys.executable] + (["-s"] if sys.flags.no_user_site else [])   # 포터블 배포본은 -s로 실행 → 서버도 사용자 site-packages 안 봄
    cmd = py + ["-m", "streamlit", "run", str(app), "--server.port", str(port)]   # cwd의 .streamlit 설정 사용
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0   # 검은 콘솔 창 숨김
    return subprocess.Popen(cmd, cwd=APP_DIR, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)


def wait_ready(port, proc, timeout=90):
    url = f"http://127.0.0.1:{port}/_stcore/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:            # 서버가 죽었으면 바로 포기
            return False
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.read().decode().strip() == "ok":
                    return True
        except OSError:
            time.sleep(0.3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", type=Path, default=APP_DIR / "app.py", help="열 Streamlit 앱 (기본: ColorCal)")
    ap.add_argument("--title", default="ColorCal — 컬러체커 보정", help="창 제목")
    a = ap.parse_args()
    app = a.app.resolve()
    log_path = LOG if app == APP_DIR / "app.py" else LOG.with_name(f"{app.stem}.log")
    port = free_port()
    proc = start_server(port, app, log_path)
    atexit.register(proc.kill)
    name = "🎨 ColorCal" if app == APP_DIR / "app.py" else a.title
    webview.settings["ALLOW_DOWNLOADS"] = True      # 앱의 받기 버튼(CSV·엑셀) → 저장 위치를 묻는 창
    win = webview.create_window(a.title, html=SPLASH.format(name=name), width=1440, height=920, min_size=(900, 600))

    def load():
        if wait_ready(port, proc):
            win.load_url(f"http://127.0.0.1:{port}")
        else:
            win.load_html("<body style=\"font-family:'Malgun Gothic',sans-serif;padding:24px\">"
                          f"앱 서버를 시작하지 못했습니다.<br>로그 파일: {log_path}</body>")

    webview.start(load)
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()


if __name__ == "__main__":
    main()
