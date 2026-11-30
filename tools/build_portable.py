"""ColorCal 휴대용(포터블) 윈도우 배포본 만들기 — 받는 사람은 압축 풀고 ColorCal.bat 더블클릭 (파이썬 설치·관리자 권한 불필요).

  python tools/build_portable.py             → dist/ColorCal_portable_<버전>.zip  (+ 풀어 둔 dist/ColorCal_<버전>/)
  python tools/build_portable.py --no-zip    → 폴더만
  python tools/build_portable.py --no-pin    → 패키지 버전을 이 PC에 깔린 버전에 맞추지 않고 최신으로

빌드 PC 조건: 윈도우 64비트, python.org 파이썬 3.11 64비트(tkinter 포함), 인터넷(python.org·PyPI).

하는 일
  1. python.org 공식 임베디드 파이썬(3.11.9, 64비트) zip을 받아 SHA-256을 확인하고 python/ 에 푼다.
     python311._pth: 표준 라이브러리 zip, python/, python/Lib/site-packages, ../app, `import site`.
     ._pth가 있으면 파이썬은 격리 모드로 돈다 — PATH·PYTHONPATH·PYTHONHOME·사용자 site-packages를 보지 않으므로
     받는 PC에 다른 파이썬이 깔려 있어도 섞이지 않는다.
  2. requirements.txt를 빌드 PC의 pip로 python/Lib/site-packages에 설치 (--target). 기본으로 이 PC에 깔린 버전에
     맞춘다(시험을 통과한 조합). pip가 만드는 실행 파일(bin/)은 빌드 PC 경로가 박혀 있어 지운다.
  3. tkinter(앱의 '찾기' 폴더 선택 창)는 임베디드 파이썬에 없어서 빌드 PC 파이썬에서 복사한다 (버전이 같아야 함).
  4. 앱 파일(app.py, desktop.py, leaf_tab.py, chartcal/, assets/, .streamlit/, 데모 사진)을 app/ 에 복사한다.
     logs/·tests/·tools/·__pycache__·_calibrated·_leaves 같은 결과 폴더와 실제 실험 사진은 넣지 않는다.
  5. ColorCal.bat(전용 창), ColorCal_브라우저.bat(브라우저), 보정하기.bat(폴더 끌어다 놓기)을 만든다 — 모두 python/ 안의
     파이썬만 쓴다. 사용설명서.md, 데이터_열_설명.md, LICENSE, THIRD_PARTY_NOTICES.txt(패키지 메타데이터로 생성)를 넣는다.
  6. 번들 파이썬으로 .pyc를 미리 만든다(checked-hash: 압축·풀기로 파일 시각이 바뀌어도 유효) → 첫 실행이 빠르다.
  7. 빌드 PC 사용자 폴더 경로가 남았는지 검사하고 zip으로 묶는다.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # colorcal/
BUILD = ROOT / "build" / "portable"
DIST = ROOT / "dist"

PY_VERSION = "3.11.9"                                 # 3.11의 마지막 윈도우 바이너리 릴리스
EMBED_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip"
EMBED_SHA256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"   # MD5 6d9aa085…17c4 = python.org 표
PTH = """python311.zip
.
Lib\\site-packages
..\\app
import site
"""

APP_FILES = ["app.py", "desktop.py", "leaf_tab.py", ".streamlit/config.toml", "assets/colorcal.ico"]
APP_DIRS = ["chartcal"]
SAMPLES = {"samples/demo_timelapse": ["*.jpg", "truth.json", "잎높이.csv"],      # tools/make_demo.py (가상 사진)
           "samples/leafscan_demo": ["*.jpg", "truth.json"]}                    # tools/make_leafscan_demo.py
DOCS = ["사용설명서.md", "데이터_열_설명.md", "LICENSE", "licenses/lgpl-3.0.txt"]   # licenses/: 패키지에 전문이 없는 것
SKIP_DIRS = {"__pycache__", ".pytest_cache", "_calibrated", "_leaves", "logs", "tests"}
# 실행에 안 쓰는 것: 패키지 자체 시험 폴더, 주피터 확장·man 페이지(share/), streamlit의 AI 에이전트 스킬 견본
# (`streamlit skills` 명령 전용, 경로가 길어 압축 풀기 260자 한계에 가장 먼저 걸림)
PRUNE = ["numpy/_core/tests", "numpy/tests", "numpy/*/tests", "pandas/tests", "pyarrow/tests", "matplotlib/tests",
         "PIL/tests", "pydeck/nbextension", "share", "streamlit/.agents"]

# 배치 파일은 일부러 ASCII만 (cmd.exe가 한글 줄을 잘못 읽는 경우가 있음). 경로는 %~dp0(이 파일 위치) 기준.
# -s: ._pth 격리 모드에서도 사용자 site-packages(%APPDATA%\\Python)는 켜져 있어서 끔.
# 괄호 블록 안에 %~dp0를 쓰지 않는다: 'ColorCal (1)' 처럼 폴더 이름에 ')'가 있으면 블록이 깨짐 → goto로.
CHECK = ('if exist "%~dp0python\\python.exe" goto :have_python\r\n'
         'echo The python folder is missing. Unzip the WHOLE zip first (right-click, Extract All), then run this again.\r\n'
         'pause\r\nexit /b 1\r\n:have_python\r\n')
UNBLOCK = (
    'rem Files unzipped from a downloaded zip carry the "from the internet" mark; .NET then refuses to load the\r\n'
    'rem window DLLs (error 0x80131515). Clear the mark once, for this folder only (same as Properties, Unblock).\r\n'
    'if exist "%~dp0python\\.unblocked" goto :unblocked\r\n'
    'powershell -NoProfile -NonInteractive -Command "Get-ChildItem -LiteralPath \'%~dp0\' -Recurse -Include'
    ' *.dll,*.exe,*.pyd | Unblock-File" >nul 2>&1\r\n'
    'echo ok>"%~dp0python\\.unblocked"\r\n'
    ':unblocked\r\n')
BATS = {
    "ColorCal.bat": (
        "@echo off\r\n"
        "rem ColorCal in its own window. Uses only the bundled Python in .\\python (nothing to install).\r\n"
        + CHECK + UNBLOCK +
        'cd /d "%~dp0app"\r\n'
        'start "" "%~dp0python\\pythonw.exe" -s "%~dp0app\\desktop.py"\r\n'),
    "ColorCal_브라우저.bat": (
        "@echo off\r\n"
        "rem ColorCal in the web browser (this PC only: http://localhost:8501). Close this window to stop the app.\r\n"
        "rem Use this if the ColorCal.bat window stays blank (no WebView2 runtime).\r\n"
        + CHECK +
        'cd /d "%~dp0app"\r\n'
        '"%~dp0python\\python.exe" -s -m streamlit run app.py --server.headless false --server.showEmailPrompt false\r\n'
        "pause\r\n"),
    "보정하기.bat": (
        "@echo off\r\n"
        "rem Drop photo folders onto this file: tidies each folder (night photos to _night, ORF/JPG into their own\r\n"
        "rem folders), then calibrates the day photos without the app window and opens report.html.\r\n"
        + CHECK +
        'cd /d "%~dp0app"\r\n'
        '"%~dp0python\\python.exe" -s -m chartcal %* --plant --organize --open\r\n'
        "echo.\r\n"
        "pause\r\n"),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def version():
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "chartcal" / "__init__.py").read_text(encoding="utf-8"))
    return m.group(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_embed():
    """python.org 임베디드 zip (캐시). 해시가 다르면 지우고 멈춘다."""
    dst = BUILD / "cache" / Path(EMBED_URL).name
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"받는 중: {EMBED_URL}")
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(EMBED_URL, timeout=120) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh)
        tmp.replace(dst)
    got = sha256(dst)
    if got != EMBED_SHA256:
        dst.unlink()
        sys.exit(f"임베디드 파이썬 해시가 다릅니다: {got} (기대 {EMBED_SHA256}). 지웠으니 다시 실행하세요.")
    return dst


def constraints(path):
    """이 PC에 깔린 패키지 버전 그대로 (시험을 통과한 조합). 로컬 빌드 버전(+local)은 PyPI에 없으므로 뺀다."""
    pins = sorted({f"{d.metadata['Name']}=={d.version}" for d in md.distributions()
                   if d.metadata["Name"] and "+" not in d.version})
    path.write_text("\n".join(pins) + "\n", encoding="utf-8")
    return path


def install_packages(sp, pin):
    """requirements.txt → sp (빌드 캐시 재사용: requirements·고정 버전이 같으면 다시 안 받음)."""
    BUILD.mkdir(parents=True, exist_ok=True)
    req = ROOT / "requirements.txt"
    cons = constraints(BUILD / "constraints.txt") if pin else None
    key = hashlib.sha256(req.read_bytes() + (cons.read_bytes() if cons else b"") + PY_VERSION.encode()).hexdigest()
    cache = BUILD / "site-packages"
    stamp = BUILD / "site-packages.key"
    if not (cache.is_dir() and stamp.is_file() and stamp.read_text() == key):
        shutil.rmtree(cache, ignore_errors=True)
        cmd = [sys.executable, "-m", "pip", "install", "--target", str(cache), "--no-compile", "--prefer-binary",
               "--disable-pip-version-check", "--no-warn-script-location", "-r", str(req)]
        if cons:
            cmd += ["-c", str(cons)]
        log("pip install → " + str(cache))
        subprocess.run(cmd, check=True)
        shutil.rmtree(cache / "bin", ignore_errors=True)          # 실행 파일: 빌드 PC 파이썬 경로가 박혀 있음
        for d in list(cache.rglob("__pycache__")):
            shutil.rmtree(d, ignore_errors=True)
        stamp.write_text(key)
    else:
        log("패키지 캐시 재사용: " + str(cache))
    shutil.copytree(cache, sp)
    for pat in PRUNE:
        for d in sp.glob(pat):
            if d.is_dir():
                shutil.rmtree(d)


def copy_tkinter(py):
    """앱의 폴더 선택 창(tkinter)용: 빌드 PC 파이썬의 tkinter·Tcl/Tk를 복사 (임베디드 배포에는 없음)."""
    base = Path(sys.base_prefix)
    shutil.copytree(base / "Lib" / "tkinter", py / "tkinter", ignore=shutil.ignore_patterns("__pycache__", "test*"))
    for f in ["_tkinter.pyd", "tcl86t.dll", "tk86t.dll"]:
        shutil.copy2(base / "DLLs" / f, py / f)
    for d in ["tcl8", "tcl8.6", "tk8.6"]:                         # _tkinter는 <prefix>/tcl/tcl8.6 을 찾음
        shutil.copytree(base / "tcl" / d, py / "tcl" / d, ignore=shutil.ignore_patterns("demos", "*.lib"))
    shutil.copy2(base / "LICENSE.txt", py / "LICENSE_python_tcltk.txt")   # 설치본 LICENSE: Tcl/Tk 등 포함 라이선스


def copy_app(app):
    for f in APP_FILES:
        (app / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, app / f)
    for d in APP_DIRS:
        shutil.copytree(ROOT / d, app / d, ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.pyc"))
    for d, pats in SAMPLES.items():
        src = ROOT / d
        if not src.is_dir():
            sys.exit(f"{src} 가 없습니다. tools/make_demo.py, tools/make_leafscan_demo.py로 먼저 만드세요.")
        (app / d).mkdir(parents=True, exist_ok=True)
        for pat in pats:
            for f in src.glob(pat):
                shutil.copy2(f, app / d / f.name)


def notices(sp, out, ver):
    """THIRD_PARTY_NOTICES.txt: 묶인 패키지마다 이름·버전·라이선스·라이선스 파일 위치 + 네이티브 라이브러리 설명."""
    rows = []
    for d in sorted(md.distributions(path=[str(sp)]), key=lambda d: d.metadata["Name"].lower()):
        m = d.metadata
        # 우선순위: License-Expression(SPDX) → License 분류자 → License 칸 첫 줄(전문이 들어 있는 경우가 많아 마지막)
        cls = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
        first = (m.get("License") or "").strip().splitlines()
        lic = (m.get("License-Expression") or "; ".join(cls) or (first[0][:70] if first else "")
               or "(메타데이터에 없음 — 라이선스 파일 참조)")
        url = m.get("Home-page") or next((u.split(",", 1)[1].strip() for u in m.get_all("Project-URL") or []
                                           if u.lower().startswith(("source", "homepage", "repository", "home"))), "")
        files = [f for f in (d.files or []) if re.search(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", f.name, re.I)]
        if lic.startswith("(") and files:                 # 메타데이터에 없으면 라이선스 파일 첫 줄 (예: "MIT License")
            head = next((l.strip() for l in (sp / files[0]).read_text(encoding="utf-8", errors="replace").splitlines()
                         if l.strip()), "")
            lic = head if 0 < len(head) <= 40 else lic
        rows.append((m["Name"], d.version, lic, url, [f"python/Lib/site-packages/{f.as_posix()}" for f in files]))
    flagged = [r for r in rows if re.search(r"(?<!L)GPL", r[2]) and not re.search(r"LGPL|Lesser", r[2])]
    lines = [f"ColorCal {ver} — 함께 묶인 제3자 소프트웨어 (THIRD-PARTY NOTICES)", "=" * 72, "",
             "이 폴더의 python/ 에는 아래 소프트웨어가 수정 없이 들어 있습니다. 각 라이선스 전문은 오른쪽 경로의 파일에",
             "있습니다 (패키지와 함께 배포됨). This bundle redistributes the following unmodified software; full licence",
             "texts are in the files listed for each package.", "",
             "1. Python 3.11.9 (embeddable package, python.org) — PSF License Version 2",
             "   python/LICENSE.txt (Python과 함께 묶인 OpenSSL·libffi·bzip2·xz·SQLite·zlib·expat 라이선스 포함)",
             "   Tcl/Tk 8.6 + tkinter (python.org Windows 설치본에서 복사) — Tcl/Tk License (BSD 계열)",
             "   python/LICENSE_python_tcltk.txt, python/tcl/tcl8.6/license.terms, python/tcl/tk8.6/license.terms", "",
             "2. 파이썬 패키지 (python/Lib/site-packages)", ""]
    for name, v, lic, url, files in rows:
        lines.append(f"- {name} {v} — {lic}")
        if url:
            lines.append(f"    {url}")
        for f in files[:4]:
            lines.append(f"    {f}")
    lines += ["", "3. 패키지 안에 들어 있는 네이티브 라이브러리 (각 패키지 라이선스 파일에 전문)", "",
              "- pi-heif: libheif, libde265 — GNU LGPL v3 (전문: licenses/lgpl-3.0.txt, 버전·출처:",
              "    python/Lib/site-packages/pi_heif-*.dist-info/licenses/LICENSES_bundled.txt).",
              "    HEIC 읽기 전용 빌드이며 x265(GPL) 인코더는 들어 있지 않음.",
              "    MinGW 런타임(libgcc_s_seh, libstdc++: GPL v3 + GCC Runtime Library Exception; libwinpthread: MIT/BSD).",
              "    소스: https://github.com/strukturag/libheif , https://github.com/strukturag/libde265 ,",
              "          https://github.com/bigcat88/pillow_heif (pi-heif 빌드 스크립트).",
              "    LGPL 라이브러리는 별도 DLL(python/Lib/site-packages 바로 아래 libheif-*.dll, libde265-*.dll)로 들어 있어",
              "    같은 인터페이스의 다른 빌드로 바꿔 넣을 수 있습니다.",
              "- opencv-python-headless: OpenCV — Apache 2.0. FFmpeg(opencv_videoio_ffmpeg*.dll) — GNU LGPL v2.1",
              "    (LGPL v2.1 전문은 아래 LICENSE-3RD-PARTY.txt 안).",
              "    소스: https://github.com/opencv/opencv-python , https://ffmpeg.org . 자세한 목록: python/Lib/site-packages/cv2/",
              "    LICENSE-3RD-PARTY.txt",
              "- rawpy: LibRaw — GNU LGPL v2.1 또는 CDDL v1.0 (선택; python/Lib/site-packages/rawpy-*.dist-info/licenses/",
              "    LICENSE.LibRaw). 소스: https://www.libraw.org , https://github.com/letmaik/rawpy",
              "- numpy: OpenBLAS·LAPACK — BSD 3-Clause; GCC 런타임 — GPL v3 + GCC Runtime Library Exception",
              "    (GPL v3 전문은 numpy LICENSE.txt 안).",
              "- Pillow: libjpeg-turbo, libpng, zlib, libtiff, libwebp, FreeType, LittleCMS, OpenJPEG 등 — 각자 허용형 라이선스",
              "    (Pillow LICENSE 파일에 전문).",
              "- pyarrow: Apache Arrow C++ 및 묶인 라이브러리 — Apache 2.0 등 (pyarrow LICENSE·NOTICE 파일).",
              "- pywebview: Microsoft WebView2 SDK DLL(Microsoft.Web.WebView2.*.dll, WebView2Loader.dll) — Microsoft",
              "    WebView2 SDK 라이선스(재배포 허용, BSD 형식). WebView2 런타임 자체는 윈도우 것을 씀(묶지 않음).",
              "- pythonnet, clr-loader — MIT. .NET Framework는 윈도우 것을 씀.",
              "- matplotlib: DejaVu·STIX 등 글꼴 — 각 글꼴 라이선스 (matplotlib LICENSE 폴더).",
              "- certifi — MPL 2.0 (수정 없이 배포, 소스 https://github.com/certifi/python-certifi).",
              "", "위 LGPL 구성요소의 소스 코드는 표시한 주소(같은 버전 태그)에서 받을 수 있습니다."]
    if flagged:
        lines += ["", "확인 필요 (GPL 표기):"] + [f"- {r[0]} {r[1]} — {r[2]}" for r in flagged]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows, flagged


def precompile(stage, py):
    log("pyc 미리 만들기 (번들 파이썬)")
    cmd = [str(py / "python.exe"), "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "checked-hash",
           "-s", str(stage), "-e", str(stage), str(py / "Lib"), str(py / "tkinter"), str(stage / "app")]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:                                   # 패키지 안 견본·템플릿 .py가 문법 오류인 경우가 있음 (무시)
        bad = [l for l in r.stdout.splitlines() if l.startswith("***")]
        log(f"  컴파일 못 한 파일 {len(bad)}개 (실행에는 안 쓰임): " + "; ".join(b[:90] for b in bad[:3]))


def leak_check(stage):
    """빌드 PC 사용자 폴더·이름이 파일 안에 남았는지 (텍스트·작은 바이너리)."""
    home = Path.home()
    needles = {s for s in (str(home), home.name, str(ROOT)) if len(s) >= 4}
    pats = [n.encode(enc) for n in needles for enc in ("utf-8", "utf-16-le")]
    hits = []
    for f in stage.rglob("*"):
        if f.is_file() and f.stat().st_size < 30_000_000:
            data = f.read_bytes()
            if any(p in data for p in pats):
                hits.append(f.relative_to(stage))
    return hits


def make_zip(stage, zpath):
    log(f"zip 만드는 중: {zpath.name}")
    tmp = zpath.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, Path(stage.name) / f.relative_to(stage))
    tmp.replace(zpath)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-zip", action="store_true", help="폴더만 만들고 zip은 안 만듦")
    ap.add_argument("--no-pin", action="store_true", help="패키지 버전을 이 PC 설치본에 맞추지 않음")
    a = ap.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2 ** 32 or sys.version_info[:2] != (3, 11):
        sys.exit("윈도우 64비트 파이썬 3.11로 실행하세요 (tkinter·pip 휠이 번들 파이썬과 같아야 함).")
    ver = version()
    stage = DIST / f"ColorCal_{ver}"
    t0 = time.time()
    log(f"ColorCal {ver} → {stage}")
    if stage.exists():
        shutil.rmtree(stage)
    py, app = stage / "python", stage / "app"
    py.mkdir(parents=True)
    with zipfile.ZipFile(fetch_embed()) as z:
        z.extractall(py)
    (py / "python311._pth").write_text(PTH, encoding="utf-8")
    install_packages(py / "Lib" / "site-packages", pin=not a.no_pin)
    copy_tkinter(py)
    copy_app(app)
    for name, text in BATS.items():
        (stage / name).write_bytes(text.encode("ascii"))
    for f in DOCS:
        if (ROOT / f).is_file():
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, stage / f)
        else:
            log(f"  (없음, 건너뜀) {f}")
    rows, flagged = notices(py / "Lib" / "site-packages", stage / "THIRD_PARTY_NOTICES.txt", ver)
    log(f"패키지 {len(rows)}개" + (f", GPL 표기 확인 필요: {[r[0] for r in flagged]}" if flagged else ", GPL 표기 없음"))
    if any(py.rglob("*x265*")):
        log("  경고: x265(GPL) 라이브러리가 들어 있습니다")
    precompile(stage, py)
    hits = leak_check(stage)
    if hits:
        log(f"  경고: 빌드 PC 경로가 남은 파일 {len(hits)}개: " + ", ".join(map(str, hits[:8])))
    files = [f for f in stage.rglob("*") if f.is_file()]
    longest = max(len(str(f.relative_to(stage.parent))) for f in files)
    info = {"version": ver, "files": len(files), "unpacked_mb": round(sum(f.stat().st_size for f in files) / 2**20, 1),
            "longest_relpath": longest, "leaks": [str(h) for h in hits]}
    if not a.no_zip:
        zpath = DIST / f"ColorCal_portable_{ver}.zip"
        make_zip(stage, zpath)
        info["zip"] = str(zpath)
        info["zip_mb"] = round(zpath.stat().st_size / 2**20, 1)
    log(json.dumps(info, ensure_ascii=False))
    log(f"끝 ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
