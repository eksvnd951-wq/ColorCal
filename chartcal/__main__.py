"""명령줄 일괄 처리.

  python -m chartcal <이미지 폴더> [폴더 ...] [--out 출력폴더] [--method auto|wb|linear|affine|rootpoly2|poly2|joint]
                     [--format jpg|png|tif16|tif16lin] [--jpg] [--plant] [--no-look] [--fixed] [--keep-dark]
                     [--organize] [--open] [--heights 잎높이.csv] [--camera-height cm] [--chart-height cm]
  보정하기.bat 에 폴더를 끌어다 놓으면 --plant --organize --open 으로 실행된다:
  먼저 사진 폴더를 정리하고(밤 사진 → _night, 종류별 → ORF·JPG 폴더; chartcal/organize.py) 낮 사진 ORF를 보정한다.
  --plant면 저장 그림의 식물을 같은 날 빛이 고른 사진의 같은 식물 색에 맞춘다 (chartcal/look.py, --no-look으로 끔).
  사진 폴더에 잎높이.csv가 있으면 잎 높이 보정을 자동으로 한다 (chartcal/height.py).
"""
import argparse
import os
from pathlib import Path

from . import height
from .correct import MODELS
from .organize import photo_folder
from .pipeline import Settings, analyze, export, finalize, no_chart_hint


def main():
    ap = argparse.ArgumentParser(prog="chartcal")
    ap.add_argument("folders", type=Path, nargs="*")
    ap.add_argument("--out", type=Path, help="출력 폴더 (폴더가 하나일 때만). 기본: 각 폴더 안 _calibrated")
    ap.add_argument("--method", default="auto", choices=["auto", *MODELS])
    ap.add_argument("--format", default="jpg", choices=["jpg", "png", "tif16", "tif16lin"],
                    help="tif16lin = 감마 없는 선형 16비트 TIFF (빛의 양에 정비례, 색 분석용)")
    ap.add_argument("--jpg", action="store_true", help="같은 이름의 RAW가 있어도 JPG 사용 (기본은 RAW)")
    ap.add_argument("--plant", action="store_true", help="식물 면적·색 지표 계산(베타)")
    ap.add_argument("--no-look", action="store_true",
                    help="저장 그림의 식물을 같은 날 빛이 고른 사진에 맞추지 않음 (차트 보정·채우기만)")
    ap.add_argument("--fixed", action="store_true", help="첫 프레임 차트 위치를 모든 프레임에 고정 사용")
    ap.add_argument("--keep-dark", action="store_true",
                    help="밤 사진(너무 어두운 사진)도 건너뛰지 않고 처리 (기본은 건너뜀, chartcal/dark.py)")
    ap.add_argument("--organize", action="store_true",
                    help="보정 전에 사진 폴더 정리: 밤 사진은 _night로, 종류별로는 ORF·JPG 폴더로 (지우지 않음, "
                         "되돌리기는 tools/sort_photos.py --undo)")
    ap.add_argument("--open", action="store_true", help="끝나면 report.html 열기")
    ap.add_argument("--dlpack", action="store_true", help="딥러닝용 묶음(zip)도 저장 (구글 드라이브 → Colab)")
    ap.add_argument("--dl-ppc", type=float, default=40.0, help="묶음 사진의 px/cm (기본 40)")
    ap.add_argument("--heights", type=Path, help=f"잎 높이 표 CSV (기본: 사진 폴더 안 {height.CSV_NAME})")
    ap.add_argument("--camera-height", type=float, help="바닥에서 카메라 렌즈까지 cm (CSV 값보다 우선)")
    ap.add_argument("--chart-height", type=float, help="바닥에서 차트 면까지 cm (CSV 값보다 우선)")
    a = ap.parse_args()

    if not a.folders:
        print("\n  사진 폴더를 '보정하기.bat'(또는 바탕화면 'ColorCal 일괄보정' 아이콘) 위로 끌어다 놓으세요.")
        print("  결과는 각 폴더 안의 _calibrated 폴더에 저장됩니다. 여러 폴더를 한 번에 놓아도 됩니다.\n")
        return
    for folder in a.folders:
        print(f"\n==== {folder}")
        if not folder.is_dir():
            print("  폴더가 아닙니다. 건너뜁니다.")
            continue
        if a.organize and not is_output(folder):
            tidy(folder)
        src = photo_folder(folder, not a.jpg)            # 종류별로 정리한 폴더면 그 안의 ORF(또는 JPG) 폴더
        if src != folder:
            print(f"  사진이 하위 폴더 {src.name}에 있어 그 폴더를 보정합니다 → 결과는 {src.name}/_calibrated")
        out = run(src, a, a.out if len(a.folders) == 1 else None)
        if out is not None and a.open:
            os.startfile(out / "report.html")


def is_output(folder):
    """보정 결과 폴더(_calibrated 등)나 정리해 둔 밤 사진 폴더를 넣은 경우 — 정리하지 않는다."""
    return any(part.startswith("_") for part in Path(folder).resolve().parts[-2:])


def tidy(folder):
    """사진 폴더 정리 (organize.py): 밤 사진 → _night, 종류별 → ORF·JPG. 이미 정리된 폴더면 옮길 것이 없다고만 알린다."""
    from .organize import organize
    print("  [정리] 밤 사진은 _night로, ORF·JPG는 종류별 폴더로 옮깁니다 (지우지 않음).")
    _, moved = organize(folder, apply=True,
                        log=lambda m: print(m) if not m.lstrip().startswith("기준(") else None)
    if moved:
        print(f'  되돌리려면 colorcal 폴더에서: python tools/sort_photos.py "{folder}" --undo')


def run(folder, a, out_dir=None):
    s = Settings(method=a.method, out_format=a.format, plant=a.plant, dl_pack=a.dlpack, dl_ppc=a.dl_ppc,
                 prefer_raw=not a.jpg, plant_look=not a.no_look, skip_dark=not a.keep_dark)
    if a.plant:
        load_heights(s, folder, a)
    log = lambda p, msg: print(f"[{p * 100:5.1f}%] {msg}", flush=True)
    frames = analyze(folder, s, log)
    if a.fixed:
        first = next((f for f in frames if f.det is not None), None)
        if first is not None:
            s.detect_mode, s.fixed_quad = "fixed", first.det.quad.tolist()
            frames = analyze(folder, s, log)
    if not frames:
        print("  이미지가 없습니다.")
        return None
    kind, med = finalize(frames, s, log)
    if kind is None:
        print("  차트를 찾은 이미지가 없습니다. 카드가 화면에 들어왔는지, 너무 작지 않은지 확인하세요.")
        hint = no_chart_hint(frames)
        if hint:
            print("  " + hint)
        return None
    print("모델별 LOOCV ΔE00 평균:", {k: round(v, 2) for k, v in med.items()}, "→ 선택:", kind)
    out = export(frames, kind, s, out_dir or folder / "_calibrated", log)
    summarize(frames, kind, out)
    return out


def load_heights(s, folder, a):
    """잎 높이 표는 --heights 또는 사진 폴더의 잎높이.csv. 카메라·차트 높이는 명령줄 값이 우선."""
    path = a.heights or folder / height.CSV_NAME
    if not path.is_file():
        if a.heights:
            print(f"[알림] 잎 높이 표를 찾을 수 없음: {path}")
        return
    rows, cam, chart = height.read_csv(path)
    s.camera_height = a.camera_height or cam
    s.chart_height = a.chart_height if a.chart_height is not None else chart
    s.heights = rows
    msg = height.describe(s.camera_height, s.chart_height, rows)
    print(f"잎 높이 보정 ({path.name}): {msg}" if msg else f"[알림] {path.name}에 카메라 높이가 없어 높이 보정을 하지 않습니다.")


def summarize(frames, kind, out):
    import numpy as np
    from .pipeline import light_flagged
    good = [f for f in frames if f.de_loo is not None and f.status != "neighbor"]
    n_nb = sum(f.status == "neighbor" for f in frames)
    fin = lambda a: float(np.nanmean(a)) if np.isfinite(np.asarray(a, float)).any() else float("nan")
    n_lt = sum(light_flagged(f) for f in frames)
    n_flag = sum(bool(f.flags) for f in frames)
    print("\n" + "=" * 56)
    print(f" 사진 {len(frames)}장 · 차트 검출 {sum(f.det is not None for f in frames)}장 · 모델: {MODELS[kind]}")
    if good:
        b = fin([fin(f.de_before) for f in good])
        l = fin([fin(f.de_loo) for f in good])
        print(f" 평균 색 오차 ΔE00: {b:.1f} → {l:.1f}  (보정 후는 LOOCV)")
    if n_lt:
        print(f" ! 차트 조명 불일치 {n_lt}장 (그늘·반사 의심) - 분석에서 빼는 것을 권장")
    if n_nb:
        print(f" ! 차트를 못 찾거나 칸 값이 안 맞아 이웃 보정 사용 {n_nb}장")
    n_dark = sum(f.status == "dark" for f in frames)
    if n_dark:
        print(f" 밤 사진 {n_dark}장은 너무 어두워 건너뜀")
    n_pot = max((len(f.pots) for f in frames if f.pots), default=0)
    if n_pot:
        print(f" 식물 표: 화분 안 식물 {n_pot}개만 (번호 P1~P{n_pot}, plants_map.jpg의 흰 원)")
    elif any(f.plants for f in frames):
        print(" 식물 표: 화분을 못 찾아 보이는 식물을 모두 넣음")
    if n_flag:
        print(f" 경고가 있는 사진 {n_flag}장: report.html 또는 report.csv의 flags 열 참고")
    print(f" 저장 위치: {out}")
    print("=" * 56)


if __name__ == "__main__":
    main()
