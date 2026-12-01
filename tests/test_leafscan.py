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


# ---------- 실제 사진에서 놓치던 것 (콩 잎, 보라·빨강 LED 온실 · 결 있는 검은 매트, 2026-11) ----------

SMALL_PPC = 30.0                                 # 차트 창 긴 변 ≈ 64 px (원본에서도 작음)


def clutter_photo(gamma=(1.0, 1.0, 1.0), gain=(1.0, 1.0, 1.0), chart=True, seed=0):
    """검은 매트 위 흰 종잇조각 80장(모두 차트 창보다 큰 '어두운 곳 속 밝은 구멍') + 작은 차트 + 잎 3장.
    gamma·gain: 채널마다 다른 거듭제곱·이득 — 아핀 맞춤으로 다 못 지우는 색 조명(LED)처럼."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    img[:] = (40, 40, 44)
    for _ in range(80):
        x, y = rng.integers(100, W - 250), rng.integers(100, H - 250)
        if abs(x - 2400) < 300 and abs(y - 1500) < 300:
            continue
        s = int(rng.integers(90, 150))
        cv2.rectangle(img, (int(x), int(y)), (int(x + s), int(y + s * rng.uniform(0.8, 1.2))), (205, 205, 200), -1)
    for cx in (900, 1300, 1700):
        cv2.ellipse(img, (cx, 1300), (int(2.5 * SMALL_PPC), int(1.4 * SMALL_PPC)), 20, 0, 360, (95, 165, 75), -1)
    if chart:
        pad = cv2.resize(make_demo.pad_cutout(), (int(4.0 * SMALL_PPC), int(4.5 * SMALL_PPC)), interpolation=cv2.INTER_AREA)
        img = make_demo.paste(img, pad.astype(np.float32), 2400, 1500, 12)
    lin = srgb_to_linear(img / 255.0) ** np.float32(gamma) * np.float32(gain)
    out = linear_to_srgb(np.clip(lin, 0, 1)) * 255 + rng.normal(0, 1.5, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def test_small_chart_among_paper_scraps_found():
    """종잇조각 구멍이 많아 넓이 순 후보 40개에 작은 차트 창이 안 들던 문제 → 색 퍼짐 순 후보로 찾고, 원본 크기로 다시 잡아 px/cm."""
    from chartcal.leafscan import find_chart
    det = find_chart(clutter_photo())
    assert det is not None and np.linalg.norm(det.quad.mean(0) - (2400, 1500)) < 10
    assert abs(det.px_per_cm / SMALL_PPC - 1) < 0.05


def test_chart_found_under_tinted_light_but_not_invented():
    """색 조명에서 아핀 맞춤 ΔE가 10을 넘어도(≈ 12) 한 방향만 뚜렷이 맞고 칸 색이 진하면 차트. 차트가 없으면 아무것도 안 잡음."""
    from chartcal.leafscan import find_chart
    tint = dict(gamma=(0.5, 2.2, 0.8), gain=(1.2, 0.45, 1.3))
    det = find_chart(clutter_photo(**tint))
    assert det is not None and det.fit_de > 10 and np.linalg.norm(det.quad.mean(0) - (2400, 1500)) < 10
    assert find_chart(clutter_photo(chart=False, **tint)) is None


def test_edge_plants_and_paper_labels_dropped(tmp_path):
    """사진 테두리에 걸린 잎, 줄기로 테두리까지 이어진 식물, 연두빛 흰 라벨(옅고 매끈함)은 뺌."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (32, 32, 34)
    P = lambda x, y: (int(x * PPC), int(y * PPC))              # noqa: E731
    leaf = (90, 160, 70)
    for x in (10, 18, 26):                                                        # 온전한 잎 3장
        cv2.ellipse(img, P(x, 18), P(2.4, 1.4), 0, 0, 360, leaf, -1)
    cv2.ellipse(img, P(0.8, 8), P(2.4, 1.4), 0, 0, 360, leaf, -1)               # 왼쪽 테두리에 잘린 잎
    cv2.line(img, P(20, 0), P(20, 5), (150, 190, 90), int(0.3 * PPC))           # 위 테두리 밖으로 이어진 줄기
    cv2.ellipse(img, P(20, 7), P(2.4, 1.4), 90, 0, 360, leaf, -1)                # 그 끝 잎
    cv2.rectangle(img, P(28, 4), P(34, 6), (205, 222, 188), -1)                  # 연두빛 흰 라벨 (C* ≈ 18)
    noise = np.random.default_rng(2).normal(0, 1.5, img.shape)
    Image.fromarray(np.clip(img + noise, 0, 255).astype(np.uint8)).save(tmp_path / "edge.jpg", quality=95)
    s = scan(tmp_path / "edge.jpg", manual_ppc=PPC)
    assert len(s.rows) == 3 and all(abs(r["cy"] / PPC - 18) < 1 for r in s.rows)
    keep = scan(tmp_path / "edge.jpg", manual_ppc=PPC, drop_edge=False)
    assert len(keep.rows) == 5                                                    # 테두리 잎 2장은 다시 셈, 라벨은 그대로 빠짐

def test_picked_leaves_total_area_and_excel(chart_scan, tmp_path):
    """잎이 아닌 번호를 빼면 총 면적에서 빠지고, 엑셀 '요약'은 '잎별'의 '잎으로 셈'을 세는 수식 (엑셀에서 바꿔도 다시 계산)."""
    import io

    from openpyxl import load_workbook

    from chartcal.leafscan import mark_not_leaf, picked, save_xlsx, to_xlsx
    s = chart_scan
    leaves, summ = picked([s], {s.name: {2, 5}})
    assert leaves["pick"].tolist() == [1, 0, 1, 1, 0, 1]
    want = sum(r["area_cm2"] for r in s.rows if r["leaf"] not in (2, 5))
    r = summ.iloc[0]
    assert r["n_picked"] == 4 and r["not_leaf"] == "2, 5" and r["n_leaves"] == 6
    assert abs(r["picked_area_cm2"] - want) < 1e-9 and abs(r["picked_mean_cm2"] - want / 4) < 1e-9
    assert picked([s])[1].iloc[0]["picked_area_cm2"] == pytest.approx(s.info["total_area_cm2"])   # 안 고르면 전부

    data = to_xlsx([s], {s.name: {2, 5}})
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["요약", "잎별", "열 설명"]
    wl, ws = wb["잎별"], wb["요약"]
    head = [c.value for c in wl[1]]
    rows = [dict(zip(head, [c.value for c in row])) for row in wl.iter_rows(min_row=2)]
    assert [x["잎으로 셈"] for x in rows] == [1, 0, 1, 1, 0, 1]
    assert sum(x["면적 cm²"] for x in rows if x["잎으로 셈"]) == pytest.approx(want)
    sh = [c.value for c in ws[1]]
    top = dict(zip(sh, [c.value for c in ws[2]]))
    assert top["파일"] == s.name and top["뺀 번호"] == "2, 5"
    assert top["고른 잎 총 면적 cm²"].startswith("=IF(") and "SUMIFS('잎별'!" in top["고른 잎 총 면적 cm²"]
    assert top["고른 잎 수"].startswith("=COUNTIFS('잎별'!")
    assert save_xlsx(data, tmp_path).read_bytes() == data

    im0 = np.asarray(Image.open(io.BytesIO(s.overlay)).convert("L"), float)
    im1 = np.asarray(Image.open(io.BytesIO(mark_not_leaf(s, {2}))).convert("L"), float)
    x, y = (np.asarray(s.rows[1]["_cnt"], float).reshape(-1, 2).mean(0) * s.draw_scale).astype(int)   # 잎 2 윤곽 중심
    assert np.abs(im1 - im0)[y - 5:y + 5, x - 5:x + 5].mean() > 10                                # 회색으로 덮임
    assert mark_not_leaf(s, ()) is s.overlay
