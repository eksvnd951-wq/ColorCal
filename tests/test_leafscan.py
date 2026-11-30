"""잎 스캔: 바닥에 펼쳐 놓은 잎 사진 → 잎별 분리·번호·측정, 줄기 떼기, 겹잎 묶기."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from chartcal.color import linear_to_srgb, srgb_to_lab_d50, srgb_to_linear
from chartcal.leafscan import reading_order, run, scan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_demo  # noqa: E402

PPC = make_demo.PPC                      # 80 px/cm
W, H = make_demo.W, make_demo.H          # 3000 × 2250 px = 37.5 × 28.1 cm
# (중심 x, y cm, 반지름 a, b cm, 각도, sRGB) — 두 줄. 둘째 줄은 높이를 조금씩 어긋나게 (같은 줄로 묶여야 함)
LEAVES = [((6, 6), (2.6, 1.3), 10, (95, 165, 75)), ((15, 6.4), (2.2, 1.0), -25, (170, 180, 70)),
          ((24, 5.7), (1.8, 1.2), 60, (120, 165, 60)), ((6, 15.5), (3.0, 1.4), 0, (110, 170, 90)),
          ((15, 16.3), (1.5, 0.8), 30, (80, 140, 60)), ((24, 15.8), (2.4, 1.6), -45, (120, 160, 70))]
GAIN = np.array([1.15, 1.0, 0.75]) * 0.95                    # 조명 색 (차트로 지워져야 함)


def photo(path, floor=(235, 233, 228), chart=True, glare=True, gain=GAIN):
    img = np.zeros((H, W, 3), np.float32)
    img[:] = floor
    for (cx, cy), (a, b), ang, col in LEAVES:
        cv2.ellipse(img, (int(cx * PPC), int(cy * PPC)), (int(a * PPC), int(b * PPC)), ang, 0, 360, col, -1)
    if glare:                                                 # 첫 잎 안의 반사 (하얗게 날아감)
        cv2.ellipse(img, (int(6 * PPC), int(6 * PPC)), (int(0.8 * PPC), int(0.3 * PPC)), 10, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(img, (int(3 * PPC), int(23.5 * PPC)), (int(23 * PPC), int(25 * PPC)), (70, 70, 68), -1)   # 검은 자
    if chart:
        img = make_demo.paste(img, make_demo.pad_cutout().astype(np.float32), 31 * PPC, 20 * PPC, 15)
    ramp = np.linspace(1.0, 0.85, W, dtype=np.float32)[None, :, None]    # 바닥 조명이 한쪽으로 어두움
    lin = srgb_to_linear(img / 255.0) * gain * ramp
    out = linear_to_srgb(lin) * 255 + np.random.default_rng(0).normal(0, 1.5, img.shape)
    out[(img == 255).all(-1)] = 255                           # 반사는 포화 그대로
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path, quality=95)
    return path


def true_area(i):
    _, (a, b), ang, _ = LEAVES[i]
    m = np.zeros((H, W), np.uint8)
    (cx, cy) = LEAVES[i][0]
    cv2.ellipse(m, (int(cx * PPC), int(cy * PPC)), (int(a * PPC), int(b * PPC)), ang, 0, 360, 1, -1)
    return m.sum() / PPC ** 2


@pytest.fixture(scope="module")
def chart_scan(tmp_path_factory):
    return scan(photo(tmp_path_factory.mktemp("ls") / "leaves.jpg"))


def test_leaves_found_numbered_and_sized(chart_scan):
    s = chart_scan
    assert s.info["calibrated"] == 1 and s.info["scale_src"] == "chart"
    assert abs(s.info["px_per_cm"] / PPC - 1) < 0.03
    assert [r["leaf"] for r in s.rows] == list(range(1, 7))
    for i, r in enumerate(s.rows):                            # 번호 = 위 줄 왼쪽부터 → LEAVES 순서
        assert abs(r["cx"] / PPC - LEAVES[i][0][0]) < 0.5
        assert abs(r["area_cm2"] / true_area(i) - 1) < 0.06, (r["leaf"], r["area_cm2"], true_area(i))
    assert s.info["n_compound"] == 6                          # 따로 놓인 잎은 한 장씩 한 분지 (뿌리 없음)
    assert not any(r["note"] for r in s.rows)


def _lab(r):
    return np.array([r["L"], r["a"], r["b"]])


def test_glare_counted_in_area_not_in_color(chart_scan, tmp_path):
    r = chart_scan.rows[0]
    assert r["glare_frac"] > 0.05
    clean = scan(photo(tmp_path / "clean.jpg", glare=False)).rows[0]
    assert abs(r["L"] - clean["L"]) < 0.5                     # 흰 반사가 색 평균에 섞이면 훨씬 밝아짐
    assert r["area_cm2"] > clean["area_cm2"] * 0.98           # 반사 자리도 잎 면적


def test_colour_same_under_other_light(chart_scan, tmp_path):
    """다른 색·세기의 빛에서 찍어도 차트로 보정하면 같은 잎은 같은 색 (보정 안 하면 크게 다름)."""
    gain = np.array([0.8, 1.0, 1.3]) * 1.2
    other = scan(photo(tmp_path / "blue.jpg", gain=gain))
    raw_a = scan(chart_scan.path, method="wb").rows          # 비교용: 화이트밸런스만
    for r, o in zip(chart_scan.rows, other.rows):
        assert np.linalg.norm(_lab(r) - _lab(o)) < 3, (r["leaf"], _lab(r), _lab(o))
    no_cal = scan(photo(tmp_path / "blue_nochart.jpg", gain=gain, chart=False), manual_ppc=PPC).rows
    assert max(np.linalg.norm(_lab(r) - _lab(o)) for r, o in zip(raw_a, no_cal)) > 8


def test_no_chart_manual_scale(tmp_path):
    s = scan(photo(tmp_path / "nochart.jpg", chart=False), manual_ppc=PPC)
    assert s.info["calibrated"] == 0 and s.info["scale_src"] == "manual"
    assert len(s.rows) == 6
    assert abs(s.rows[3]["area_cm2"] / true_area(3) - 1) < 0.04
    s2 = scan(tmp_path / "nochart.jpg")                       # 크기 기준이 아예 없으면 cm 값은 비움
    assert len(s2.rows) == 6 and np.isnan(s2.rows[0]["area_cm2"]) and "크기 기준 없음" in s2.info["flags"]


def test_dark_floor(tmp_path):
    s = scan(photo(tmp_path / "dark.jpg", floor=(28, 28, 32), glare=False))
    assert len(s.rows) == 6
    assert abs(s.rows[5]["area_cm2"] / true_area(5) - 1) < 0.06


def test_reading_order():
    items = [(1, (50, 210), 40), (2, (10, 200), 40), (3, (90, 10), 40), (4, (20, 25), 40)]
    assert reading_order(items) == [4, 3, 2, 1]


def test_run_saves_tables(tmp_path):
    photo(tmp_path / "a.jpg")
    scans, out = run(tmp_path, method="linear")
    leaves = pd.read_csv(out / "leaves.csv")
    photos = pd.read_csv(out / "leaves_summary.csv")
    assert len(leaves) == 6 and photos.loc[0, "n_leaves"] == 6 and photos.loc[0, "model"] == "linear"
    assert (out / "overlays" / "a_leaves.jpg").is_file()


def test_only_leaf_colour_inside_floor(tmp_path):
    """붉은 물체는 '초록 잎'에서 빠지고 '초록 + 붉은 잎'에서 잡힘. 바닥 판 밖(콘크리트 띠) 위 초록 조각은 뺌."""
    img = np.asarray(Image.open(photo(tmp_path / "base.jpg", chart=False, glare=False))).copy()
    img[:, :int(2.5 * PPC)] = (120, 115, 100)                                # 왼쪽 콘크리트 띠
    cv2.ellipse(img, (int(1.2 * PPC), int(12 * PPC)), (int(0.9 * PPC), int(0.6 * PPC)), 0, 0, 360, (90, 160, 70), -1)
    cv2.ellipse(img, (int(15 * PPC), int(11 * PPC)), (int(1.5 * PPC), int(1.0 * PPC)), 0, 0, 360, (170, 50, 70), -1)
    Image.fromarray(img).save(tmp_path / "mixed.jpg", quality=95)
    green = scan(tmp_path / "mixed.jpg", manual_ppc=PPC)
    assert len(green.rows) == 6                                # 붉은 잎·콘크리트 위 조각 빠짐
    red = scan(tmp_path / "mixed.jpg", manual_ppc=PPC, hues="green_red")
    assert len(red.rows) == 7
    whole = scan(tmp_path / "mixed.jpg", manual_ppc=PPC, floor_only=False)
    assert len(whole.rows) == 7                                # 판 밖도 보면 콘크리트 위 초록 조각도 잡힘


def plant_photo(path):
    """뿌리째 펼친 식물: 뿌리(갈색) → 원줄기 → 마디 두 곳에서 잎자루 → 끝에서 소엽 3장, 줄기 끝 생장점. 검은 매트."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (32, 32, 34)
    P = lambda x, y: (int(x * PPC), int(y * PPC))              # noqa: E731
    stem, leaf = (150, 190, 90), (90, 160, 70)
    cv2.ellipse(img, P(4.5, 14), P(2.0, 1.2), 0, 0, 360, (150, 110, 60), -1)                 # 뿌리
    cv2.line(img, P(6, 14), P(30, 14), stem, int(0.6 * PPC))                                  # 원줄기
    for x, dy in ((13, -1), (22, 1)):                                                         # 마디: 잎자루 6 cm
        jy = 14 + 6 * dy
        cv2.line(img, P(x, 14), P(x, jy), stem, int(0.3 * PPC))
        cv2.line(img, P(x - 0.8, jy), P(x + 0.8, jy), stem, int(0.2 * PPC))                   # 작은잎자루
        cv2.line(img, P(x, jy), P(x, jy + dy), stem, int(0.2 * PPC))
        cv2.ellipse(img, P(x, jy + 3.4 * dy), P(2.4, 1.4), 90, 0, 360, leaf, -1)              # 끝 소엽
        for sx in (-1, 1):
            cv2.ellipse(img, P(x + sx * 2.8, jy), P(2.0, 1.3), 0, 0, 360, leaf, -1)          # 옆 소엽
    cv2.circle(img, P(30.4, 14), int(0.55 * PPC), leaf, -1)                                   # 생장점
    noise = np.random.default_rng(1).normal(0, 1.5, img.shape)
    Image.fromarray(np.clip(img + noise, 0, 255).astype(np.uint8)).save(path, quality=95)
    return path


def test_stems_cut_and_leaflets_grouped_from_root(tmp_path):
    s = scan(plant_photo(tmp_path / "plant.jpg"), manual_ppc=PPC)
    assert s.info["root"] == 1 and s.info["n_compound"] == 2
    comp = [r["compound"] for r in s.rows]
    assert comp[:6] == [1] * 3 + [2] * 3                       # 뿌리에서 가까운 마디(x = 13 cm)가 분지 1, 잎 1–3
    assert all(abs(r["cx"] / PPC - 13) < 4 for r in s.rows[:3])
    apex = [r for r in s.rows if r["compound"] is None]
    assert len(apex) == 1 and "생장점" in apex[0]["note"] and abs(apex[0]["cx"] / PPC - 30.4) < 0.5
    side = [r for r in s.rows[:6] if r["area_cm2"] < 9]        # 옆 소엽 π·2.0·1.3 ≈ 8.2 cm² (작은잎자루 자국만큼 오차)
    assert len(side) == 4 and all(abs(r["area_cm2"] / (np.pi * 2.0 * 1.3) - 1) < 0.06 for r in side)
    assert s.rows[0]["base_cm"] < s.rows[3]["base_cm"]          # 뿌리에서 붙은 곳까지 줄기 길이


def test_touching_leaflets_split():
    from chartcal.leafscan import split_touching
    m = np.zeros((400, 600), np.int32)
    cv2.circle(m, (200, 200), 80, 1, -1)
    cv2.circle(m, (350, 200), 80, 1, -1)                         # 두 잎이 10 px 겹침 (잘록한 곳 폭 56 px)
    out = split_touching(m, 40.0)
    assert len(np.unique(out)) == 3
    a, b = [(out == v).sum() for v in np.unique(out)[1:]]
    assert abs(a / b - 1) < 0.1


def test_overlapping_leaves_cut_at_concave_points():
    """두 잎이 넓게 겹쳐(거리변환 봉우리 하나) 윤곽이 엇갈리는 오목점 두 곳을 잇는 선으로 나뉨. 위 잎 가장자리(어두운 선)를 따라 자름."""
    from chartcal.leafscan import split_overlaps
    m = np.zeros((500, 700), np.uint8)
    cv2.ellipse(m, (260, 250), (160, 90), 15, 0, 360, 1, -1)
    cv2.ellipse(m, (440, 260), (160, 90), -10, 0, 360, 1, -1)       # 80 px 넘게 겹침
    gray = np.full(m.shape, 0.5, np.float32)
    top = np.zeros(m.shape, np.uint8)
    cv2.ellipse(top, (440, 260), (160, 90), -10, 0, 360, 1, 2)       # 위 잎 가장자리 (그림자 선)
    gray[top > 0] = 0.3
    out = split_overlaps(m.astype(np.int32), 40.0, gray)
    vals = [v for v in np.unique(out) if v]
    assert len(vals) == 2
    right = cv2.ellipse(np.zeros(m.shape, np.uint8), (440, 260), (160, 90), -10, 0, 360, 1, -1) > 0
    part = max(vals, key=lambda v: ((out == v) & right).sum())
    iou = ((out == part) & right).sum() / ((out == part) | right).sum()
    assert iou > 0.93                                                # 위 잎은 가장자리를 따라 통째로


def test_single_wavy_leaf_not_cut():
    from chartcal.leafscan import split_overlaps
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = 1 + 0.04 * np.sin(14 * t)                                    # 물결진 가장자리 (아이스플랜트 잎처럼)
    pts = np.c_[300 + 200 * r * np.cos(t), 200 + 110 * r * np.sin(t)].astype(np.int32)
    m = cv2.fillPoly(np.zeros((400, 600), np.uint8), [pts], 1)
    out = split_overlaps(m.astype(np.int32), 40.0, np.full(m.shape, 0.5, np.float32))
    assert len(np.unique(out)) == 2
