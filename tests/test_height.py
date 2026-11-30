"""잎 높이 보정: 계산식, 분지 평균, 날짜 보간, 개체별 값, CSV, 파이프라인 적용."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from chartcal import height
from chartcal.pipeline import Settings, analyze, finalize

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "samples" / "demo_timelapse"


def test_area_factor():
    assert height.area_factor(1.0, 40, 0) == pytest.approx((39 / 40) ** 2)   # 잎이 1 cm 높으면 면적이 줄어듦
    assert height.area_factor(4.0, 45, 5) == pytest.approx((41 / 40) ** 2)   # 차트보다 낮으면 늘어남
    assert height.area_factor(float("nan"), 40, 0) == 1.0
    assert height.area_factor(50, 40, 0) == 1.0                              # 카메라보다 높은 값은 무시


def test_branch_mean_and_dates():
    rows = [{"날짜": "2026-11-03", "식물": "전체", "1분지": 6, "2분지": 6.4, "3분지": None, "4분지": 6.2, "5분지": ""},
            {"날짜": "2026.11.10", "식물": "", "1분지": 7, "2분지": 7.4, "3분지": 7.2}]
    t = height.clean(rows)
    assert t["height"].tolist() == pytest.approx([6.2, 7.2])                # 비운 칸은 빼고 평균
    at = lambda s: height.height_at(t, datetime.fromisoformat(s), "P2")
    assert at("2026-11-01") == pytest.approx(6.2)                           # 첫 측정 전 = 첫 값
    assert at("2026-11-06 12:00") == pytest.approx(6.7)                     # 두 측정 사이 = 직선 보간
    assert at("2026-11-20") == pytest.approx(7.2)                           # 마지막 측정 뒤 = 마지막 값


def test_plant_override():
    t = height.clean([{"식물": "전체", "1분지": 5}, {"식물": "P1", "1분지": 8}])
    assert height.height_at(t, None, "P1") == 8
    assert height.height_at(t, None, "P1*") == 8
    assert height.height_at(t, None, "P2") == 5


def test_csv_roundtrip(tmp_path):
    p = tmp_path / height.CSV_NAME
    p.write_text("날짜,식물,카메라,차트,1분지,2분지\n2026-11-03,전체,42,5,6,6.4\n2026-11-10,전체,,,7,7.4\n",
                 encoding="utf-8-sig")
    rows, cam, chart = height.read_csv(p)
    assert (cam, chart) == (42, 5) and len(rows) == 2
    assert height.clean(rows)["height"].tolist() == pytest.approx([6.2, 7.2])
    height.write_csv(p, rows, cam, chart)
    rows2, cam2, chart2 = height.read_csv(p)
    assert (cam2, chart2) == (42, 5)
    assert height.clean(rows2)["height"].tolist() == pytest.approx([6.2, 7.2])


def test_pipeline_applies_factor():
    """가상 타임랩스: 잎이 차트보다 1 cm 높다고 넣으면 모든 개체 면적이 (39/40)²배가 된다."""
    if not (DEMO / "truth.json").exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_demo.py")], check=True)
    s0 = Settings(plant=True, n_plants=3)
    frames = analyze(DEMO, s0)
    finalize(frames, s0)
    a0 = {(f.name, p["id"]): p["area_cm2"] for f in frames for p in f.plants}
    s1 = Settings(plant=True, n_plants=3, camera_height=40, chart_height=0, heights=[{"식물": "전체", "1분지": 1}])
    finalize(frames, s1)
    a1 = {(f.name, p["id"]): p["area_cm2"] for f in frames for p in f.plants}
    assert a0.keys() == a1.keys() and a0
    assert all(a1[k] / a0[k] == pytest.approx((39 / 40) ** 2) for k in a0)
    assert all(p["height_cm"] == 1 for f in frames for p in f.plants)
