"""실제 카드 사진 + 가상 온실 타임랩스로 검출·보정·크기·식물 지표를 검증."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chartcal import reference as ref
from chartcal.color import srgb_to_lab_d50
from chartcal.correct import AUTO_CANDIDATES
from chartcal.detect import detect
from chartcal.pipeline import Settings, analyze, export, finalize, light_flagged

ROOT = Path(__file__).resolve().parents[1]
PHOTO = ROOT / "samples" / "card_photo.jpg"
DEMO = ROOT / "samples" / "demo_timelapse"


def _photo():
    return np.asarray(Image.open(PHOTO).convert("RGB"))


def test_real_photo_detect():
    d = detect(_photo())
    assert d is not None and d.fit_de < 5
    assert d.scale_src == "pad" and 90 < d.px_per_cm < 105
    L = srgb_to_lab_d50(d.rgb)[ref.NEUTRAL, 0]
    assert np.all(np.diff(L) < 0)          # 무채색 줄이 흰색→검정 순서로 잡혔는가(방향 판정)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rotation_invariant(k):
    """사진을 90° 단위로 돌려도 같은 칸 순서로 샘플링되어야 한다."""
    base = detect(_photo()).rgb
    rot = detect(np.ascontiguousarray(np.rot90(_photo(), k))).rgb
    assert np.abs(rot - base).max() < 0.03


@pytest.fixture(scope="module")
def demo_frames():
    truth = DEMO / "truth.json"
    if not truth.exists() or "card_shadow" not in truth.read_text(encoding="utf-8"):
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_demo.py")], check=True)
    s = Settings(plant=True, n_plants=3)
    frames = analyze(DEMO, s)
    kind, _ = finalize(frames, s)
    return frames, kind, s


def test_demo_detection_and_fallback(demo_frames):
    frames, kind, _ = demo_frames
    assert kind in AUTO_CANDIDATES
    assert [f.status for f in frames].count("ok") == 9
    assert frames[5].status == "neighbor"           # 잎이 가린 프레임


def test_demo_light_warning(demo_frames):
    """그림자가 차트에만 드리운 프레임 8만 '차트 조명 불일치'로 잡혀야 한다 (조명 자체가 바뀐 프레임은 제외)."""
    frames = demo_frames[0]
    assert [i for i, f in enumerate(frames) if light_flagged(f)] == [8]
    assert frames[8].props["chart_light"] < 0.75


def test_demo_scale(demo_frames):
    ppc = np.array([f.props["px_per_cm"] for f in frames_ok(demo_frames)])
    assert np.all(np.abs(ppc / 80 - 1) < 0.02)       # 가상 장면은 80 px/cm


def test_rejected_chart_frame(demo_frames, monkeypatch, tmp_path):
    """차트는 찾았지만 칸 값이 안 맞아 보정을 거부한 사진: 이웃 보정으로 처리되고 자기 보정 결과(ΔE, px/cm)가
    남지 않아야 한다 (앱 개요 탭이 px_per_cm KeyError로 멈추던 문제). 다시 계산하면 이전 판정이 남지 않아야 한다."""
    import copy

    from chartcal import pipeline
    frames = copy.deepcopy(demo_frames[0])
    real = pipeline.evaluate_joint

    def bad_joint(rgbs, clips, *a, **k):              # 세 번째 사진만 칸 값이 서로 안 맞는 것으로
        models, de_after, de_loo, M = real(rgbs, clips, *a, **k)
        de_after[2] += 10
        return models, de_after, de_loo, M

    monkeypatch.setattr(pipeline, "evaluate_joint", bad_joint)
    finalize(frames, Settings(method="joint"))
    f = frames[2]
    assert f.status == "neighbor" and f.de_loo is None and f.de_after is None and "px_per_cm" not in f.props
    good = [g for g in frames if g.de_loo is not None]
    assert len(good) == 8 and all("px_per_cm" in g.props for g in good)
    from chartcal.report import write_csvs                    # 저장(report.csv·patches.csv)도 멈추지 않아야
    write_csvs(frames, tmp_path)
    rows = [r for r in (tmp_path / "patches.csv").read_text(encoding="utf-8-sig").splitlines() if r.startswith(f.name)]
    assert len(rows) == 24 and all(r.endswith(",,") for r in rows)  # 차트 값은 남기되 보정 후 오차는 빈칸

    finalize(frames, Settings(method="linear"))      # 다시 계산: 이번엔 자기 차트로 보정
    assert f.status == "ok" and f.de_loo is not None and "px_per_cm" in f.props and not f.model_from


def test_demo_color_consistency(demo_frames):
    """조명이 0.7–1.3배, 색온도가 크게 바뀌어도 변하지 않는 식물(P3)의 보정 후 색은 일정해야 한다."""
    P3 = [plant(f, "P3") for f in frames_ok(demo_frames)]
    L = np.array([p["L"] for p in P3])
    area = np.array([p["area_cm2"] for p in P3])
    assert L.std() < 0.5
    assert area.std() / area.mean() < 0.02


def test_demo_growth_and_darkening(demo_frames):
    P2 = [plant(f, "P2") for f in frames_ok(demo_frames)]
    area = np.array([p["area_cm2"] for p in P2])
    L = np.array([p["L"] for p in P2])
    assert np.ptp(area[4:]) / area[4:].mean() < 0.12   # 4일째부터 생장 정지
    assert L[-1] < L[3] - 10                           # 점점 어두워짐


def test_demo_look_targets(demo_frames, tmp_path):
    """식물 지표를 켜면 식물마다 색 맞춤(look.py) 목표가 정해지고 report.csv에 사진별 방식이 남는다.
    가상 타임랩스는 하루 한 장이라 경고 없는 사진은 제 자신이 기준 → 목표가 자기 분포와 같아 그림이 바뀌지 않는다."""
    from chartcal.report import write_csvs
    frames = frames_ok(demo_frames)
    for f in frames:
        assert "look" in f.props
        for p in f.plants:
            assert "look" in p and "look_target" in p
            if p["look_refs"]:
                assert p["look_refs"] == 1
                assert np.allclose(p["look_target"][0], p["look"][0]) and np.allclose(p["look_target"][1], p["look"][1])
    write_csvs(demo_frames[0], tmp_path)
    head = (tmp_path / "report.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert "look" in head


def test_export(demo_frames, tmp_path):
    frames, kind, s = demo_frames
    export(frames, kind, s, tmp_path)
    assert len(list((tmp_path / "corrected").glob("*.jpg"))) == 10
    for name in ("report.csv", "patches.csv", "report.html", "settings.json", "plants.csv", "plants_map.jpg"):
        assert (tmp_path / name).stat().st_size > 0


def test_plants_table_and_id_map(demo_frames, tmp_path):
    """식물 표(plants.csv): 사진 × 식물마다 한 줄, 차트 조명 경고·이웃 보정 사진은 use = 0과 이유.
    report.csv의 식물 열은 번호 순서(P2 < P10, 별표는 뒤). 식물 번호 그림은 첫·마지막 사진 두 장이고 보고서에 들어간다."""
    import csv
    from PIL import Image
    from chartcal.pipeline import light_flagged
    from chartcal.report import plant_key
    frames, kind, s = demo_frames
    export(frames, kind, s, tmp_path)
    with open(tmp_path / "plants.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == sum(len(f.plants) for f in frames)
    bad = {f.name for f in frames if f.status == "neighbor" or light_flagged(f)}
    assert bad and all((r["use"] == "0") == (r["file"] in bad) for r in rows)
    assert all(r["note"] for r in rows if r["use"] == "0")
    f0 = next(f for f in frames if f.plants)
    r0 = next(r for r in rows if r["file"] == f0.name and r["plant"] == f0.plants[0]["id"])
    assert float(r0["area_cm2"]) == pytest.approx(f0.plants[0]["area_cm2"], abs=1e-3)
    assert sorted(["P10", "P2", "P3*", "P1", "P12*"], key=plant_key) == ["P1", "P2", "P10", "P3*", "P12*"]
    w, h = Image.open(tmp_path / "plants_map.jpg").size
    assert w > 1900 and h > 500                                           # 두 장을 옆으로
    assert "식물 번호" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_dlpack(demo_frames, tmp_path):
    """딥러닝용 묶음: 모든 사진이 같은 크기·약 40 px/cm이고, 쓸 사진(use)과 원래 기록이 들어간다."""
    import dataclasses
    import io
    import zipfile

    import pandas as pd
    frames, kind, s = demo_frames
    export(frames, kind, dataclasses.replace(s, dl_pack=True, save_overlay=False), tmp_path)
    (zp,) = tmp_path.glob("*_dl.zip")
    with zipfile.ZipFile(zp) as z:
        df = pd.read_csv(io.BytesIO(z.read("frames.csv")), encoding="utf-8-sig")
        sizes = {Image.open(io.BytesIO(z.read(f"images/{n}"))).size for n in df.file}
        assert {"report.csv", "settings.json"} <= set(z.namelist())
    assert len(df) == 10 and len(sizes) == 1                  # 카메라 고정 → 사진 크기 모두 같음
    assert np.all(np.abs(df.px_per_cm / 40 - 1) < 0.02)
    assert sizes.pop()[0] == df.img_w[0]
    assert df.use.tolist().count(0) == 2                      # 이웃 보정 1장 + 차트 조명 경고 1장


def frames_ok(demo):
    """정상 검출 + 차트 조명 경고 없는 프레임 (분석에 쓸 프레임)."""
    return [f for f in demo[0] if f.status == "ok" and not light_flagged(f)]


def plant(frame, pid):
    return next(p for p in frame.plants if p["id"] == pid)


def test_heic_folder(tmp_path):
    """아이폰 HEIC(pillow-heif): 목록·EXIF 촬영 시각·차트 검출·보정·저장이 JPG처럼 된다 (가상 타임랩스 세 장을 HEIC로)."""
    pytest.importorskip("pillow_heif")
    src = sorted(p for p in DEMO.glob("*.jpg"))[:3]
    if not src:
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_demo.py")], check=True)
        src = sorted(p for p in DEMO.glob("*.jpg"))[:3]
    for i, p in enumerate(src):
        with Image.open(p) as im:
            ex = im.getexif()
            ex.get_ifd(0x8769)[36867] = f"2026:11:30 {9 + i:02d}:00:00"
            im.convert("RGB").save(tmp_path / f"IMG_{i:04d}.HEIC", exif=ex.tobytes(), quality=95)
    s = Settings(plant=True, n_plants=3)
    frames = analyze(tmp_path, s)
    kind, _ = finalize(frames, s)
    assert [f.path.suffix for f in frames] == [".HEIC"] * 3
    assert [f.time.hour for f in frames] == [9, 10, 11]
    assert all(f.status == "ok" and f.model is not None for f in frames)
    out = tmp_path / "out"
    export(frames, kind, s, out)
    assert len(list((out / "corrected").glob("*.jpg"))) == 3
