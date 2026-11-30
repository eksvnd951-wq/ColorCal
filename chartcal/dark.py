"""너무 어두운(밤) 사진 가려내기와 정리.

타임랩스를 하루 내내 찍으면 밤 사진은 카메라가 노출을 최대로 늘려도 거의 검게 나온다. 차트도 식물도 안 보여서 보정할 수
없고, 그대로 두면 '차트 미검출 → 이웃 보정'으로 처리돼 시간만 쓰고 표를 어지럽힌다.

판정: 카메라가 만든 사진(JPG, 없으면 RAW 속 미리보기 JPG)의 평균 밝기(0–255)가 DARK_MEAN보다 낮으면 밤 사진.
  TG-7 2026-11 (F8·F2.8, −2 EV, 1시간 간격 189장): 18–06시 104장은 평균 0.0–4.7, 07–17시 85장은 29.6–131.
  사이가 비어 있어 12로 가른다. RAW 속 미리보기를 못 꺼내면 RAW를 현상한 값으로 본다(밤 1.2–10.5, 낮 37–48).

보정(pipeline.analyze)은 밤 사진을 읽지 않고 건너뛴다(status = "dark"). 파일 정리는 organize.py가 한다:
밤 사진과 같은 이름의 파일(ORF·JPG 등)을 폴더 안 `_night`로 옮긴다. 지우지 않는다.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image

from .raw import RAW_EXT

try:                   # 아이폰 HEIC: pi-heif(읽기 전용, 배포본) 또는 pillow-heif가 있으면 PIL로 열림 (EXIF 촬영 시각·방향 포함)
    from pi_heif import register_heif_opener
except ImportError:
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        register_heif_opener = None
if register_heif_opener is not None:
    register_heif_opener()
    HEIF_EXT = {".heic", ".heif"}
else:                  # 둘 다 없으면 HEIC는 건너뜀
    HEIF_EXT = set()
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"} | HEIF_EXT    # pipeline이 이것을 씀
DARK_MEAN = 12.0       # 평균 밝기(0–255)가 이보다 낮으면 밤 사진
DARK_FLAG = "너무 어두움 (밤 사진) — 건너뜀"
NIGHT_DIR = "_night"
SMALL = (400, 300)


def preview(path):
    """사진의 작은 미리보기(RGB uint8, 긴 변 약 400 px) — 빨리 읽는다. RAW는 속에 든 미리보기 JPG, 없으면 현상."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        try:
            import rawpy
            with rawpy.imread(str(path)) as r:
                th = r.extract_thumb()
                im = Image.open(io.BytesIO(th.data)) if th.format == rawpy.ThumbFormat.JPEG else Image.fromarray(th.data)
                im.draft("RGB", SMALL)
                im = im.convert("RGB")
                im.thumbnail((SMALL[0], SMALL[0]), Image.BILINEAR)
                return np.asarray(im)
        except Exception:                                   # 미리보기가 없거나 못 읽음 → 센서 값을 현상
            from . import raw
            _, enc, _ = raw.load(path)
            im = Image.fromarray((np.clip(enc, 0, 1) * 255 + 0.5).astype(np.uint8))
            im.thumbnail((SMALL[0], SMALL[0]), Image.BILINEAR)
            return np.asarray(im)
    with Image.open(path) as im:
        im.draft("RGB", SMALL)
        im = im.convert("RGB")
        im.thumbnail((SMALL[0], SMALL[0]), Image.BILINEAR)
        return np.asarray(im)


def brightness(rgb_u8):
    """평균 밝기 (0–255, Rec.601 휘도)."""
    return float((np.asarray(rgb_u8, np.float32) @ np.float32([0.299, 0.587, 0.114])).mean())


def is_dark(path, thr=DARK_MEAN):
    return brightness(preview(path)) < thr


def _stems(folder):
    """폴더의 사진을 이름(확장자 뺀 것)별로 묶는다 → {이름: [파일…]} (밝기는 JPG 우선으로 잰다)."""
    out = {}
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in RAW_EXT | IMAGE_EXT:
            out.setdefault(p.stem, []).append(p)
    return out


def scan(folder, thr=DARK_MEAN):
    """폴더의 사진마다 밝기를 잰다 → [{"stem", "files", "time", "brightness", "dark"}] 시간 순."""
    from .pipeline import read_exif
    rows = []
    for stem, files in _stems(folder).items():
        src = next((p for p in files if p.suffix.lower() in IMAGE_EXT), files[0])
        try:
            b = brightness(preview(src))
        except Exception:
            continue                                        # 못 읽는 파일은 그대로 둔다
        rows.append({"stem": stem, "files": files, "time": read_exif(src).get("time"), "brightness": b, "dark": b < thr})
    rows.sort(key=lambda r: (r["time"] is None, r["time"] or 0, r["stem"]))
    return rows


def _hour_span(hours):
    """찍힌 시(0–23)들 → "18~6시대"처럼 자정을 넘는 범위로 (가장 길게 빈 시간대의 뒤에서 시작).
    화면에 찍는 글자는 cp949(한글 윈도 명령 창)에 있는 것만 쓴다 — 줄표(–)는 없어서 오류가 난다."""
    hs = sorted(set(hours))
    if len(hs) == 1:
        return f"{hs[0]}시대"
    gaps = [((hs[(i + 1) % len(hs)] - h) % 24, i) for i, h in enumerate(hs)]
    start = (max(gaps)[1] + 1) % len(hs)
    return f"{hs[start]}~{hs[start - 1]}시대"
