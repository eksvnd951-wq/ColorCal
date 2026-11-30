"""사진 폴더 정리 — 밤 사진은 _night로, 종류(ORF·JPG)별로는 하위 폴더로. 지우지 않고, 되돌릴 수 있다.

  python tools/sort_photos.py "사진 폴더" [폴더 ...]          무엇을 옮길지만 보여 줌
  python tools/sort_photos.py "사진 폴더" --apply             실제로 옮김
  python tools/sort_photos.py "사진 폴더" --ask               보여 주고 물어본 뒤 옮김
  python tools/sort_photos.py "사진 폴더" --undo              옮긴 것을 원래 폴더로 되돌림
  --no-split   종류별로 나누지 않음 (밤 사진만 옮김)
  --no-night   밤 사진을 가리지 않음 (종류별로만 나눔)

보정하기.bat은 보정 전에 이 정리를 자동으로 한다. 이 도구는 미리 보기·되돌리기·한 가지만 할 때 쓴다.
정리한 뒤:  사진폴더/ORF, 사진폴더/JPG (낮 사진) · 사진폴더/_night/ORF, _night/JPG (밤 사진) · 사진폴더/_sorted.csv (기록)
보정은 '사진폴더'를 넣어도 ORF 폴더를 알아서 찾아 읽는다. 판정·규칙은 chartcal/dark.py, chartcal/organize.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chartcal.dark import DARK_MEAN, NIGHT_DIR
from chartcal.organize import organize, undo


def main(argv=None):
    ap = argparse.ArgumentParser(description="밤 사진은 _night로, 종류별(ORF·JPG)로는 하위 폴더로 옮긴다")
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--apply", action="store_true", help="실제로 옮김 (없으면 무엇을 옮길지만 보여 줌)")
    ap.add_argument("--ask", action="store_true", help="보여 주고 물어본 뒤 옮김")
    ap.add_argument("--undo", action="store_true", help="옮긴 파일을 원래 폴더로 되돌림")
    ap.add_argument("--no-split", action="store_true", help="종류별(ORF·JPG)로 나누지 않음")
    ap.add_argument("--no-night", action="store_true", help="밤 사진을 가리지 않음")
    ap.add_argument("--to", default=NIGHT_DIR, help=f"밤 사진을 옮길 하위 폴더 이름 (기본 {NIGHT_DIR})")
    ap.add_argument("--thr", type=float, default=DARK_MEAN, help=f"밤 사진으로 볼 평균 밝기 0~255 (기본 {DARK_MEAN:g})")
    a = ap.parse_args(argv)
    for folder in a.folders:
        print(f"\n==== {folder}")
        if not folder.is_dir():
            print("  폴더가 아닙니다. 건너뜁니다.")
            continue
        if a.undo:
            undo(folder, a.to)
            continue
        kw = dict(night=not a.no_night, split=not a.no_split, to=a.to, thr=a.thr)
        info, _ = organize(folder, False, **kw)
        n = sum(info["by_dir"].values())
        go = a.apply
        if a.ask and n:
            go = input(f"  {n}개 파일을 옮길까요? (y/n) ").strip().lower() in ("y", "yes", "ㅛ")
        if go and n:
            organize(folder, True, log=lambda m: print(m) if m.lstrip().startswith(("→", "[")) else None, **kw)
        elif n and not a.ask:
            print("  (옮기려면 --apply를 붙이세요)")


if __name__ == "__main__":
    main()
