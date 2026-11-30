"""사진 폴더 정리 — 밤 사진은 `_night`로, 종류(ORF·JPG)별로는 하위 폴더로. 지우지 않고, 덮어쓰지 않고, 되돌릴 수 있다.

정리한 뒤의 모양 (둘 다 할 때):
    사진폴더/
      ORF/            낮 사진 RAW   ← 보정은 여기를 읽는다 (결과는 ORF/_calibrated)
      JPG/            낮 사진 JPG
      _night/ORF/     밤 사진 RAW
      _night/JPG/     밤 사진 JPG
      _sorted.csv     옮긴 기록 (파일, 옮긴 곳, 촬영 시각, 밝기)

- 밤 사진 판정은 dark.py (카메라 사진의 평균 밝기). 같은 이름의 ORF·JPG는 함께 움직인다.
- 종류별 분류는 폴더에 종류가 둘 이상 있을 때만 한다 (ORF만 있는 폴더는 그대로).
- 이미 `_night`에 섞여 있는 파일(예전에 밤 사진만 옮긴 폴더)도 종류별로 나눈다.
- 사진 폴더에 있던 잎높이.csv는 RAW 폴더로 함께 옮긴다 (보정이 사진 폴더에서 찾으므로).
- 사진이 아닌 파일, 다른 하위 폴더(_calibrated 등)는 건드리지 않는다.
- 화면에 찍는 글자는 cp949(한글 윈도 명령 창)에 있는 것만 쓴다.
"""
import csv
import shutil
from datetime import datetime
from pathlib import Path

from .dark import DARK_MEAN, IMAGE_EXT, NIGHT_DIR, _hour_span, scan
from .raw import RAW_EXT

LOG_NAME = "_sorted.csv"
HEIGHTS = "잎높이.csv"
TYPE_NAME = {".jpg": "JPG", ".jpeg": "JPG", ".tif": "TIF", ".tiff": "TIF", ".heic": "HEIC", ".heif": "HEIC"}       # 그 밖은 확장자를 대문자로 (ORF, DNG, PNG …)


def type_dir(path):
    """파일 종류별 하위 폴더 이름: _B050001.ORF → "ORF", a.jpeg → "JPG"."""
    ext = Path(path).suffix.lower()
    return TYPE_NAME.get(ext, ext[1:].upper())


def _photos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in RAW_EXT | IMAGE_EXT)


def _type_dirs(folder):
    """folder 바로 아래의 종류별 폴더 (이름이 그 안 사진의 종류와 같은 폴더)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return [d for d in sorted(folder.iterdir())
            if d.is_dir() and any(type_dir(p) == d.name for p in _photos(d))]


def plan(folder, night=True, split=True, to=NIGHT_DIR, thr=DARK_MEAN):
    """무엇을 어디로 옮길지 → (moves [(파일, 옮길 곳, 촬영 시각, 밝기)], 요약 dict). 아무것도 옮기지 않는다."""
    folder = Path(folder)
    rows = scan(folder, thr) if night else []
    is_night = {r["stem"]: r for r in rows if r["dark"]}
    root, old_night = _photos(folder), _photos(folder / to)
    kinds = {type_dir(p) for p in root + old_night}
    kinds |= {d.name for d in _type_dirs(folder) + _type_dirs(folder / to)}
    split = split and len(kinds) >= 2
    moves = []
    for p in root:
        r = is_night.get(p.stem)
        dst = folder
        if r is not None:
            dst = dst / to
        if split:
            dst = dst / type_dir(p)
        if dst != folder:
            moves.append((p, dst / p.name, r["time"] if r else None, r["brightness"] if r else None))
    if split:
        for p in old_night:                                  # 예전에 밤 사진만 옮겨 섞여 있는 것
            moves.append((p, folder / to / type_dir(p) / p.name, None, None))
        raw_kinds = sorted(k for k in kinds if f".{k.lower()}" in RAW_EXT)
        if (folder / HEIGHTS).is_file() and raw_kinds:
            moves.append((folder / HEIGHTS, folder / raw_kinds[0] / HEIGHTS, None, None))
    times = [r["time"] for r in is_night.values() if r["time"]]
    info = {"photos": len(rows) if night else len({p.stem for p in root}), "night": len(is_night), "split": split,
            "kinds": sorted(kinds), "night_span": (min(times), max(times), _hour_span(t.hour for t in times)) if times else None,
            "edge": sorted(rows, key=lambda r: abs(r["brightness"] - thr))[:3] if is_night else [],
            "by_dir": {}}
    for _, dst, _, _ in moves:
        key = str(dst.parent.relative_to(folder)).replace("\\", "/")
        info["by_dir"][key] = info["by_dir"].get(key, 0) + 1
    return moves, info


def organize(folder, apply=False, night=True, split=True, to=NIGHT_DIR, thr=DARK_MEAN, log=print):
    """폴더를 정리한다 (apply=False면 무엇을 옮길지만 알려 줌). → (요약 dict, 옮긴 파일 수)
    같은 이름이 이미 있으면 그 파일은 건너뛴다(덮어쓰지 않음). 옮긴 기록은 폴더의 _sorted.csv에 덧붙인다."""
    folder = Path(folder)
    moves, info = plan(folder, night, split, to, thr)
    if night:
        if info["night"]:
            t0, t1, span = info["night_span"] or (None, None, "")
            when = f", {t0:%m/%d %H:%M} ~ {t1:%m/%d %H:%M}, {span}" if t0 else ""
            log(f"  밤 사진 {info['night']}장 / 전체 {info['photos']}장{when}")
            log("  기준(평균 밝기 %g)에 가장 가까운 사진: " % thr
                + ", ".join(f"{r['stem']} {r['brightness']:.1f}{' 밤' if r['dark'] else ' 낮'}" for r in info["edge"]))
        else:
            log(f"  밤 사진 없음 (전체 {info['photos']}장)")
    if split and not info["split"]:
        log(f"  종류가 하나뿐이라({', '.join(info['kinds']) or '사진 없음'}) 종류별로 나누지 않습니다.")
    for d, n in sorted(info["by_dir"].items()):
        log(f"  {d}/  <- {n}개 파일")
    if not moves:
        log("  옮길 파일이 없습니다.")
        return info, 0
    if not apply:
        return info, 0
    moved, skipped = 0, 0
    new_log = not (folder / LOG_NAME).exists()
    with open(folder / LOG_NAME, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["file", "moved_to", "time", "brightness", "moved_at"])
        now = datetime.now().isoformat(sep=" ", timespec="seconds")
        for src, dst, t, b in moves:
            if dst.exists():
                log(f"  [건너뜀] 이미 있음: {dst.relative_to(folder)}")
                skipped += 1
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            except OSError as e:                             # 다른 프로그램이 쓰는 중 등
                log(f"  [건너뜀] 옮기지 못함: {src.name} ({e.strerror or e})")
                skipped += 1
                continue
            w.writerow([src.name, str(dst.parent.relative_to(folder)).replace("\\", "/"),
                        t.isoformat(sep=" ") if t else "", "" if b is None else round(b, 2), now])
            moved += 1
    log(f"  → {moved}개 파일을 옮겼습니다." + (f" (건너뜀 {skipped}개)" if skipped else ""))
    return info, moved


def undo(folder, to=NIGHT_DIR, log=print):
    """정리한 것을 되돌린다: 종류별 폴더와 _night(그 안의 종류별 폴더 포함)의 사진을 원래 폴더로 (같은 이름이 있으면 건너뜀).
    빈 폴더는 지운다. _calibrated 같은 다른 폴더와 사진이 아닌 파일은 그대로. → 되돌린 파일 수"""
    folder = Path(folder)
    night = folder / to
    dirs = _type_dirs(night) + ([night] if night.is_dir() else []) + _type_dirs(folder)
    n = 0
    for d in dirs:
        extra = [d / HEIGHTS] if (d / HEIGHTS).is_file() else []
        for p in _photos(d) + extra:
            if (folder / p.name).exists():
                log(f"  [건너뜀] 원래 폴더에 이미 있음: {p.name}")
                continue
            try:
                shutil.move(str(p), str(folder / p.name))
                n += 1
            except OSError as e:
                log(f"  [건너뜀] 옮기지 못함: {p.name} ({e.strerror or e})")
    for d in dirs:                                           # 안쪽 폴더부터 (dirs 순서: _night/종류 → _night → 종류)
        for name in ("_moved.csv",):                         # 예전 밤 사진 정리의 기록
            if d.is_dir() and not any(q.name != name for q in d.iterdir()):
                (d / name).unlink(missing_ok=True)
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    if n and (folder / LOG_NAME).is_file() and not _type_dirs(folder) and not night.is_dir():
        (folder / LOG_NAME).unlink()
    log(f"  → {n}개 파일을 되돌렸습니다.")
    return n


def photo_folder(folder, prefer_raw=True):
    """보정할 사진이 든 폴더: folder에 사진이 없고 종류별 하위 폴더(ORF·JPG …)가 있으면 그쪽.
    prefer_raw면 RAW 폴더를, 아니면(또는 RAW를 못 읽으면) JPG 같은 그림 폴더를 고른다. 없으면 folder 그대로."""
    from .raw import rawpy
    folder = Path(folder)
    if not folder.is_dir() or _photos(folder):
        return folder
    subs = _type_dirs(folder)
    raws = [d for d in subs if f".{d.name.lower()}" in RAW_EXT and rawpy is not None]
    imgs = [d for d in subs if f".{d.name.lower()}" not in RAW_EXT]
    pick = (raws or imgs) if prefer_raw else (imgs or raws)
    return pick[0] if pick else folder
