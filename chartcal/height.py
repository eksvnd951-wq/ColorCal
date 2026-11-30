"""잎 높이 보정.

잎이 차트보다 높으면 카메라에 더 가까워 실제보다 크게 찍힌다 (카메라 40 cm에서 1 cm 높으면 면적 +5%).
직접 잰 잎 높이를 넣으면 그만큼 면적을 되돌린다. 말림지수처럼 비율인 지표는 영향을 받지 않는다.

높이는 모두 같은 바닥(작업대 윗면 등)에서 잰 cm:
  카메라   렌즈 높이            차트   색칸 면 높이
  1–5분지  분지별 잎 높이 평균 — 다섯 값(비운 칸 제외)의 평균을 개체 면적 보정에 쓴다
날짜를 넣어 여러 줄을 쓰면 그 사이 사진은 날짜에 따라 직선으로 이어서 계산한다.
식물 칸에 P1처럼 개체 ID를 쓰면 그 개체만, 비우거나 '전체'면 모든 개체에 적용한다.
사진 폴더에 잎높이.csv를 두면 명령줄·끌어다 놓기 실행에서도 자동으로 쓴다.
"""
import numpy as np
import pandas as pd

BRANCHES = [f"{i}분지" for i in range(1, 6)]
COLUMNS = ["날짜", "식물", *BRANCHES]
CSV_NAME = "잎높이.csv"
_ALL = {"", "전체", "all", "nan", "none"}


def template():
    """빈 입력 표 한 줄 (모든 개체 공통, 날짜 없음 = 항상)."""
    return pd.DataFrame({"날짜": pd.Series([pd.NaT], dtype="datetime64[ns]"), "식물": ["전체"],
                         **{b: [np.nan] for b in BRANCHES}})


def read_csv(path):
    """잎높이.csv → (표 dict 목록, 카메라 높이, 차트 높이). 카메라·차트 열은 처음 나오는 값만 쓴다."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]

    def first(col):
        v = pd.to_numeric(df[col], errors="coerce").dropna() if col in df else []
        return float(v.iloc[0]) if len(v) else 0.0

    return df.reindex(columns=COLUMNS).to_dict("records"), first("카메라"), first("차트")


def write_csv(path, rows, camera, chart):
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce", format="mixed").dt.strftime("%Y-%m-%d")
    df.insert(2, "카메라", [camera] + [None] * (len(df) - 1))
    df.insert(3, "차트", [chart] + [None] * (len(df) - 1))
    df.to_csv(path, index=False, encoding="utf-8-sig")


def clean(rows):
    """입력 표 → 분지 평균 높이(height)와 날짜(time)를 붙이고, 높이가 하나도 없는 줄은 뺀다."""
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df["height"] = df[BRANCHES].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    df["식물"] = df["식물"].astype(str).str.strip()
    df["time"] = pd.to_datetime(df["날짜"], errors="coerce", format="mixed")
    return df[df["height"].notna()].reset_index(drop=True)


def height_at(table, when=None, plant_id=""):
    """그 시각·개체의 잎 높이. 개체 전용 줄이 있으면 그 줄, 없으면 '전체' 줄. 측정일 밖은 가장 가까운 측정값."""
    if table is None or table.empty:
        return np.nan
    rows = table[table["식물"] == str(plant_id).rstrip("*")]     # P1* = 기준 프레임에 없던 덩어리
    if rows.empty:
        rows = table[table["식물"].str.lower().isin(_ALL)]
    if rows.empty:
        return np.nan
    dated = rows[rows["time"].notna()].sort_values("time")
    if dated.empty or when is None:
        return float((dated if len(dated) else rows)["height"].iloc[0])
    x = [t.timestamp() for t in dated["time"]]
    return float(np.interp(pd.Timestamp(when).timestamp(), x, dated["height"].to_numpy(float)))


def area_factor(h, camera, chart=0.0):
    """면적에 곱할 값 = ((카메라 − 잎) / (카메라 − 차트))². 잎이 차트보다 높으면 1보다 작다. 입력이 이상하면 1."""
    if not (np.isfinite(h) and camera and camera > max(h, chart)):
        return 1.0
    return ((camera - h) / (camera - chart)) ** 2


def apply(frames, camera, chart, rows):
    """개체 면적에 높이 보정을 곱하고, 쓴 잎 높이를 height_cm에 남긴다."""
    table = clean(rows or [])
    if not camera or table.empty:
        return
    for f in frames:
        for p in f.plants:
            p["height_cm"] = height_at(table, f.time, p["id"])
            p["area_cm2"] *= area_factor(p["height_cm"], camera, chart)


def describe(camera, chart, rows):
    """입력 확인용 한 줄 (첫 줄 기준)."""
    table = clean(rows or [])
    if not camera or table.empty:
        return ""
    h = float(table["height"].iloc[0])
    if camera <= max(h, chart):
        return "카메라 높이가 잎·차트보다 높아야 합니다."
    return (f"잎이 차트보다 {h - chart:+.1f} cm → 면적 ×{area_factor(h, camera, chart):.3f}"
            f" (카메라와 차트 사이 {camera - chart:.1f} cm)")
