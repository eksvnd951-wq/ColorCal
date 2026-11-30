"""잎 형태 지표·말림지수 검증 — 정답을 아는 도형과 가상 잎 말림 타임랩스(tools/make_leaf_demo.py)."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from chartcal.leaf import labels_from_coco, measure_frame, measure_masks, rle_decode
from chartcal.leafseries import daily, hinge_fit, run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_leaf_demo  # noqa: E402


def ellipse(ppc, a, b, ang=0.0):
    """화소 중심이 타원 안이면 1 (그리기 함수의 테두리 편향 없음). a, b: 반지름(cm)."""
    size = int(ppc * (2 * max(a, b) + 2))
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    t = np.radians(ang)
    u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)
    return ((u / (a * ppc)) ** 2 + (v / (b * ppc)) ** 2 <= 1).astype(np.int32)


def leaf_shape(ppc, ang=0.0, eps=0.0, k=5, L=4.0, W=2.0):
    """도란형 잎: 반폭 ∝ sin(π·u^1.4)^0.9, 가장자리 물결 진폭 eps·k개."""
    size = int(ppc * (L + 2))
    u = np.linspace(0, 1, 400)
    h = W / 2 * np.sin(np.pi * u ** 1.4) ** 0.9 * (1 + eps * np.sin(2 * np.pi * k * u))
    P = (np.vstack([np.c_[u * L, h], np.c_[u * L, -h][::-1]]) - [L / 2, 0]) * ppc
    t = np.radians(ang)
    P = P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T + size / 2
    m = np.zeros((size, size), np.int32)
    cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return m


# ---------- 잎 하나 ----------

@pytest.mark.parametrize("ppc", [20, 40, 100])
def test_ellipse_metrics(ppc):
    r = measure_frame(ellipse(ppc, 3, 1, 30), ppc)[0]
    assert r["area"] == pytest.approx(np.pi * 3, rel=0.02)
    assert r["length"] == pytest.approx(6, rel=0.02)
    assert r["width_max"] == pytest.approx(2, rel=0.02)
    assert r["width_mean"] == pytest.approx(np.pi / 2, rel=0.02)      # 면적 ÷ 길이 = πab ÷ 2a
    assert r["bend"] < 0.02 and not r["occluded"]


@pytest.mark.parametrize("ppc", [20, 40, 100])
def test_convex_outline(ppc):
    """볼록 도형은 해상도·방향과 관계없이 물결 지수 ≈ 0, 볼록도·solidity ≈ 1."""
    for m in (ellipse(ppc, 3, 1, 20), ellipse(ppc, 2, 2), ellipse(ppc, 2, 1.2, 75)):
        r = measure_frame(m, ppc)[0]
        assert r["waviness"] < 0.02 and r["convexity"] > 0.98 and r["solidity"] > 0.98


@pytest.mark.parametrize("ppc", [40, 100])
@pytest.mark.parametrize("shape", ["ellipse", "leaf"])
def test_rotation_invariant(ppc, shape):
    """0–165° 돌려도 길이·폭/길이 비가 ±1.5% 안 (잎 길이 150 px 이상)."""
    make = (lambda a: ellipse(ppc, 3, 1, a)) if shape == "ellipse" else (lambda a: leaf_shape(ppc, a))
    rs = [measure_frame(make(a), ppc)[0] for a in range(0, 180, 15)]
    for k in ("aspect", "length"):
        v = np.array([r[k] for r in rs])
        assert (v.max() - v.min()) / 2 / np.median(v) < 0.015, k


def test_wavy_margin():
    flat = measure_frame(leaf_shape(40, 25), 40)[0]
    wavy = measure_frame(leaf_shape(40, 25, eps=0.08, k=7), 40)[0]
    assert wavy["waviness"] > 0.3 > 3 * flat["waviness"]
    assert wavy["convexity"] < flat["convexity"] - 0.02
    assert wavy["solidity"] < flat["solidity"] - 0.03


@pytest.mark.parametrize("theta", [90, 140, 200])
def test_curved_band_length(theta):
    """끝이 평평한 굽은 띠(반지름 5 cm, 두께 0.8 cm): 중심선 길이 = 5·θ."""
    ppc = 40
    R, t = 5 * ppc, 0.8 * ppc
    ang = np.radians(np.linspace(-theta / 2, theta / 2, 400)) - np.pi / 2
    ring = np.c_[np.cos(ang), np.sin(ang)]
    size = int(2 * R + 4 * t)
    P = np.vstack([ring * (R + t / 2), (ring * (R - t / 2))[::-1]]) + [size / 2, size / 2 + R / 2]
    m = np.zeros((size, size), np.int32)
    cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    r = measure_frame(m, ppc)[0]
    assert r["length"] == pytest.approx(5 * np.radians(theta), rel=0.03)
    assert r["width_max"] == pytest.approx(0.8, rel=0.1)
    assert r["bend"] > 0.05


def test_contact_and_fragments():
    lab = np.zeros((400, 760), np.int32)
    cv2.ellipse(lab, (200, 200), (110, 45), 0, 0, 360, 1, -1)
    cv2.ellipse(lab, (300, 200), (45, 25), 0, 0, 360, 2, -1)       # 1번 잎 끝에 올라앉은 작은 잎 → 윤곽 절반 이상이 1번과 맞닿음
    cv2.ellipse(lab, (560, 300), (70, 30), 0, 0, 360, 3, -1)       # 떨어진 잎
    cv2.ellipse(lab, (600, 110), (90, 30), 0, 0, 360, 4, -1)
    cv2.line(lab, (600, 60), (600, 160), 0, 9)                     # 4번 잎을 가로지르는 틈 → 두 조각
    r = {x["leaf"]: x for x in measure_frame(lab, 40)}
    assert r["L2"]["contact"] > 0.25 and r["L2"]["occluded"]
    assert 0 < r["L1"]["contact"] < r["L2"]["contact"]
    assert r["L3"]["contact"] == 0 and not r["L3"]["occluded"]
    assert r["L4"]["frag"] > 0.3 and r["L4"]["occluded"]


def test_overlapping_masks():
    """겹칠 수 있는 모델 출력(마스크 목록)은 겹친 부분을 양쪽 잎에 모두 넣어 잰다."""
    a = np.pad(ellipse(40, 2, 1, 0), ((0, 0), (0, 100))).astype(bool)
    b = np.roll(a, 60, axis=1)
    r = measure_masks([a, b], 40, names=["A", "B"])
    assert [x["leaf"] for x in r] == ["A", "B"]
    assert r[0]["area"] == pytest.approx(r[1]["area"], rel=0.01)
    assert r[0]["area"] == pytest.approx(a.sum() / 40 ** 2, rel=0.01)


def _rle_counts(mask):
    flat = mask.T.ravel().astype(np.uint8)
    counts = np.diff(np.r_[0, np.flatnonzero(np.diff(flat)) + 1, flat.size]).tolist()
    return ([0] + counts) if flat[0] else counts


def _rle_string(counts):
    """pycocotools rleToString과 같은 압축 (6비트/문자)."""
    out = []
    for i, x in enumerate(counts):
        x = x - counts[i - 2] if i > 2 else x
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if c & 0x10 else (x != 0)
            out.append(chr((c | 0x20 if more else c) + 48))
    return "".join(out)


def test_coco_roundtrip(tmp_path):
    lab = np.zeros((300, 400), np.int32)
    cv2.ellipse(lab, (100, 150), (70, 30), 20, 0, 360, 1, -1)
    cv2.ellipse(lab, (250, 100), (60, 25), -30, 0, 360, 2, -1)
    cv2.ellipse(lab, (310, 220), (50, 28), 80, 0, 360, 3, -1)
    cnt = max(cv2.findContours((lab == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
              key=cv2.contourArea)
    size = [300, 400]
    anns = [  # 잎 1: 다각형, 잎 2: 숫자 목록 RLE, 잎 3: 압축 문자열 RLE (CVAT 추적 번호 7·8·9)
        {"id": 11, "image_id": 5, "segmentation": [cnt.reshape(-1).astype(float).tolist()], "attributes": {"track_id": 7}},
        {"id": 12, "image_id": 5, "segmentation": {"size": size, "counts": _rle_counts(lab == 2)}, "attributes": {"track_id": 8}},
        {"id": 13, "image_id": 5, "segmentation": {"size": size, "counts": _rle_string(_rle_counts(lab == 3))},
         "attributes": {"track_id": 9}}]
    coco = {"images": [{"id": 5, "file_name": "sub/IMG_0001.JPG", "width": 400, "height": 300}],
            "annotations": anns, "categories": [{"id": 1, "name": "leaf"}]}
    p = tmp_path / "leaves.json"
    p.write_text(json.dumps(coco), encoding="utf-8")
    lab2, names = labels_from_coco(p)["IMG_0001.JPG"]
    assert sorted(names.values()) == ["L7", "L8", "L9"]
    assert np.array_equal(rle_decode({"size": size, "counts": _rle_string(_rle_counts(lab == 3))}), lab == 3)
    a = {r["leaf"]: r for r in measure_frame(lab, 40, names={1: "L7", 2: "L8", 3: "L9"})}
    b = {r["leaf"]: r for r in measure_frame(lab2, 40, names=names)}
    for k in a:
        assert b[k]["area"] == pytest.approx(a[k]["area"], rel=0.02)
        assert b[k]["length"] == pytest.approx(a[k]["length"], rel=0.02)


def test_hinge_fit_recovers_breakpoint():
    t = np.arange(-3, 18, 1.0)
    y = 0.04 * np.clip(t - 6.3, 0, None) + np.random.default_rng(1).normal(0, 0.005, t.size)
    f = hinge_fit(t, y, t_min=0)
    assert abs(f["t0"] - 6.3) < 0.5 and f["c"] > 0.03 and f["p"] < 1e-6
    flat = hinge_fit(t, np.random.default_rng(2).normal(0, 0.01, t.size), t_min=0)
    assert flat["p"] > 0.01


# ---------- 가상 잎 말림 타임랩스 ----------

@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = make_leaf_demo.make(tmp_path_factory.mktemp("leaf_demo"), photos=False, seed=0)
    truth = json.loads((out / "truth.json").read_text(encoding="utf-8"))
    df, summary, res = run(out / "masks", report=out / "report.csv", treat=truth["treat"], out=out / "results",
                           log=lambda *a: None)
    return df, summary.set_index("leaf"), truth, res


def test_demo_onsets(demo):
    df, s, truth, _ = demo
    for leaf, info in truth["leaves"].items():
        if info["onset_day"] is None:
            assert not s.loc[leaf, "onset_ok"], leaf                   # 대조 잎은 말림으로 잡히면 안 됨
        else:
            assert s.loc[leaf, "onset_ok"], leaf
            assert abs(s.loc[leaf, "onset_day"] - info["onset_day"]) <= 1.5, leaf
            assert s.loc[leaf, "curl_final"] > 0.2


def test_demo_controls_flat_despite_growth(demo):
    """대조 잎은 면적이 4배 넘게 자라도 말림지수(폭/길이 비 변화)는 0 근처 — 생장 효과 상쇄."""
    df, s, truth, _ = demo
    for leaf, info in truth["leaves"].items():
        if info["onset_day"] is None:
            d = daily(df[(df["leaf"] == leaf) & df["valid"]])
            assert s.loc[leaf, "area_rel_final"] > 3.5, leaf
            assert d["curl"].abs().median() < 0.02 and d["curl"].abs().max() < 0.05, leaf


def test_demo_contact_and_outputs(demo):
    df, s, truth, res = demo
    contact = df.groupby("leaf")["contact"].median()
    assert contact["L5"] > 0.03 and contact["L6"] > 0.03            # 맞닿은 잎 쌍
    assert contact[["L1", "L2", "L3", "L4"]].max() == 0
    assert df["valid"].mean() > 0.95
    for f in ("leaf_metrics.csv", "leaf_summary.csv", "leaf_curl.png"):
        assert (res / f).exists(), f
    m = pd.read_csv(res / "leaf_metrics.csv", encoding="utf-8-sig")
    assert {"curl", "aspect", "solidity", "waviness", "contact", "occluded"} <= set(m.columns)


def test_cli_with_photos_only(tmp_path):
    """report.csv 없이 사진 EXIF 시간 + --ppc(사진 기준)로 실행, 색 지표·확인 그림까지."""
    demo = make_leaf_demo.make(tmp_path / "d", photos=True, seed=3, days=4)
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "chartcal.leafseries", str(demo / "masks"), "--photos", str(demo / "photos"),
           "--ppc", "40", "--baseline-days", "1", "--overlay", "--out", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    m = pd.read_csv(out / "leaf_metrics.csv", encoding="utf-8-sig")
    assert m["leaf"].nunique() == 6 and m["file"].nunique() == 12
    assert m["L"].between(20, 70).all() and (m["G"] > m["R"]).all()   # 초록 잎 색이 들어왔는가
    assert len(list((out / "overlays").glob("*.jpg"))) == 12


def wavy_leaf(lab, c, length, width, ang, amp, value, waves=20, n=720):
    """타원 잎 + 가장자리 잔물결(amp = 반폭 대비 진폭). amp 0 = 매끈한 상추형, 클수록 꼬불꼬불."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = length / 2 * np.cos(t), width / 2 * np.sin(t)
    nx, ny = width / 2 * np.cos(t), length / 2 * np.sin(t)                     # 바깥 방향(법선)
    k = amp * width / 2 * np.sin(waves * t) / np.hypot(nx, ny)
    x, y = x + k * nx, y + k * ny
    ca, sa = np.cos(ang), np.sin(ang)
    pts = np.c_[c[0] + ca * x - sa * y, c[1] + sa * x + ca * y]
    cv2.fillPoly(lab, [np.round(pts).astype(np.int32)], value)


def wave_leaf(length_px, amp_px, wavelength_cm, ppc=40.0):
    """폭이 길이의 절반인 잎에 진폭 amp_px, 파장 wavelength_cm(cm)인 물결 → (crinkle, ruffle)."""
    lab = np.zeros((int(length_px * 1.6),) * 2, np.int32)
    per = np.pi * (1.5 * (length_px / 2 + length_px / 4) - np.sqrt(length_px ** 2 / 8))   # 타원 둘레 (px)
    waves = max(2, int(per / (wavelength_cm * ppc))) if amp_px else 4
    wavy_leaf(lab, (int(length_px * 0.8),) * 2, length_px, length_px / 2, 0.4, amp_px / (length_px / 4), 1,
              waves=waves, n=max(720, waves * 24))
    r = measure_frame(lab, ppc)[0]
    return r["crinkle"], r["ruffle"]


def test_wave_bands():
    """잔물결(파장 3 mm, 성숙·CAM 쪽)은 crinkle, 큰 물결(파장 2.5 cm, V4–5 C3 상추형)은 ruffle로 갈린다 (40 px/cm)."""
    for length in (80, 160, 480):                                           # 잎 길이 2·4·12 cm
        assert max(wave_leaf(length, 0, 0)) < 0.02                         # 매끈한 잎: 둘 다 0 근처
        c, r = wave_leaf(length, 2.4, 0.3)                                  # 진폭 0.6 mm 잔물결
        assert 0.15 < c < 0.3 and r < 0.03                                  # 잎 크기와 상관없이 비슷한 값
    c, r = wave_leaf(480, 16, 2.5)                                          # 12 cm 잎의 진폭 4 mm 큰 물결
    assert r > 0.1 and c < 0.03


def test_crinkle_onset(tmp_path):
    """대조 잎은 계속 매끈(C3 상추형), 처리 잎은 5일째부터 꼬불꼬불해짐 → 꼬불꼬불 시작 5일 ± 1.5, 대조는 시작 없음."""
    rng = np.random.default_rng(0)
    masks = tmp_path / "masks"
    masks.mkdir()
    rows, t0 = [], pd.Timestamp("2026-11-01 08:00")
    for day in range(12):
        for h in (0, 4, 8):
            lab = np.zeros((400, 600), np.int32)
            grow = 1 + 0.02 * day
            amp = 0.15 * float(np.clip((day - 5) / 4, 0, 1))
            wavy_leaf(lab, (170, 200), 200 * grow, 90 * grow, 0.3 + rng.normal(0, 0.03), 0.01, 1)
            wavy_leaf(lab, (430, 200), 200 * grow, 90 * grow, -0.4 + rng.normal(0, 0.03), amp, 2)
            name = f"f{day:02d}{h:02d}.png"
            cv2.imwrite(str(masks / name), lab.astype(np.uint16))
            rows.append({"file": name, "time": t0 + pd.Timedelta(days=day, hours=h), "px_per_cm": 40.0})
    pd.DataFrame(rows).to_csv(tmp_path / "report.csv", index=False)
    _, s, out = run(masks, report=tmp_path / "report.csv", treat="2026-11-03 00:00", out=tmp_path / "out", log=lambda *a: None)
    s = s.set_index("leaf")
    assert s.loc["L2", "crinkle_onset_ok"] and abs(s.loc["L2", "crinkle_onset_day"] - 3.33) < 1.0   # 실제: 처리 3.3일 뒤(5일째 08시)
    assert not s.loc["L1", "crinkle_onset_ok"] and abs(s.loc["L1", "crinkle_final"]) < 0.02
    assert s.loc["L2", "crinkle_final"] > 0.08
    assert abs(s.loc["L2", "curl_final"]) < 0.05 and not s.loc["L2", "onset_ok"]                 # 꼬불꼬불만으론 말림 아님
    assert (out / "leaf_crinkle.png").exists()
