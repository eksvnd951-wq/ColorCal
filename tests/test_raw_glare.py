"""RAW 경로(EXIF 읽기·포화 칸 처리)와 joint 보정, 햇빛 반사 처리(잎 면적·색상각)를 가상 데이터로 검증."""
import struct
from datetime import datetime

import cv2
import numpy as np
import pytest

from chartcal import reference as ref
from chartcal.color import linear_to_srgb
from chartcal.correct import evaluate_joint, fit_joint, joint_models
from chartcal.detect import CELL, _DST, sample_patches
from chartcal.plant import glare_on_leaf, hue_deg, plant_metrics
from chartcal.raw import read_exif

CAM = np.array([[0.55, 0.30, 0.05], [0.25, 0.95, 0.30], [0.02, 0.20, 0.70]])   # 가상 카메라: sRGB → 센서 RGB


def test_raw_view_paints_clipped_white(monkeypatch, tmp_path):
    """보기용 RAW 그림(오버레이·보정 전 화면)에서 포화 픽셀은 분홍이 아니라 흰색."""
    from chartcal import pipeline, raw
    img = np.zeros((4, 4, 3), np.uint8)
    img[1, 1] = (255, 120, 255)                      # 화이트밸런스 때문에 분홍으로 현상된 포화 픽셀
    clip3 = np.zeros((4, 4, 3), bool)
    clip3[1, 1, 1] = True                            # 초록만 포화돼도 보기용 그림에서는 흰색
    monkeypatch.setattr(raw, "load_lin", lambda p, m=None: (np.zeros((4, 4, 3), np.float32), clip3, {}))
    monkeypatch.setattr(raw, "display", lambda lin, info: img.copy())
    out = pipeline.load_rgb(tmp_path / "x.orf")
    assert (out[1, 1] == 255).all() and (out[0, 0] == 0).all()


LEAF_C = np.array([0.25, 0.65, 0.10])                # 가상 잎 색 (카메라 RGB 비율)
LIGHT_W = np.array([0.33, 0.34, 0.33])               # 가상 빛의 색


def _sunlit_leaf(n=60, seed=0):
    """왼→오른쪽으로 밝아지는 잎(잎 밝기 0.5→3.0) + 오른쪽에 반사광 원(가장자리 s=0.4, 한가운데 s=2.5).
    → (참값, 관측값(1에서 포화), 채널별 포화)."""
    yy, xx = np.mgrid[:n, :n]
    m = 0.5 + 2.5 * xx / (n - 1)
    d = np.hypot(yy - n / 2, xx - 45)
    s = np.where(d < 3, 2.5, np.where(d < 8, 0.4, 0.0))
    true = m[..., None] * LEAF_C + s[..., None] * LIGHT_W
    true = true + np.random.default_rng(seed).normal(0, 0.004, true.shape)
    clip3 = true >= 0.98
    return true, np.minimum(true, 1.0).astype(np.float32), clip3


def test_recover_green_only_pixels():
    """초록만 포화된 잎 픽셀: 남은 빨강·파랑과 주변 잎 색으로 초록을 되살림 (반사광이 섞여도). 세 채널 포화는 그대로."""
    from chartcal.recover import recover
    true, obs, clip3 = _sunlit_leaf()
    k = clip3.sum(-1)
    lin, done = recover(obs, clip3, ~clip3.any(-1), clip3.any(-1), LIGHT_W, radius=8)
    g_only = (k == 1) & clip3[..., 1]
    assert g_only.sum() > 500 and done[g_only].mean() > 0.95
    err = np.abs(lin[..., 1] - true[..., 1]) / true[..., 1]
    assert np.median(err[g_only & done]) < 0.03 and np.percentile(err[g_only & done], 95) < 0.10
    spec = g_only & done & (np.hypot(*np.mgrid[:60, :60] - np.array([30, 45])[:, None, None]) < 8)
    assert spec.sum() > 50 and np.median(err[spec]) < 0.06          # 반사광이 섞인 곳도 맞춤
    assert not done[k == 3].any()                                   # 세 채널 포화는 알 수 없음
    assert (lin[clip3] >= obs[clip3] - 1e-6).all()                  # 포화값보다 작게 두지 않음


def test_recover_needs_leaf_nearby():
    from chartcal.recover import recover
    _, obs, clip3 = _sunlit_leaf()
    lin, done = recover(obs, clip3, np.zeros(obs.shape[:2], bool), clip3.any(-1), LIGHT_W, radius=8)
    assert not done.any() and np.array_equal(lin, obs)


def test_correct_raw_recovers_leaf_glare():
    """보정 단계: 흙 위 잎의 포화 반사 → 초록으로 되살리고, 되살린 픽셀은 잎 면적·색에 들어감."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    n = 120
    soil = np.array([0.10, 0.07, 0.05], np.float32)
    true = np.broadcast_to(soil, (n, n, 3)).copy()
    leaf_true, _, _ = _sunlit_leaf(60, seed=1)
    true[30:90, 30:90] = leaf_true
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    model = Model("linear", np.eye(3))
    out, ref_lin, clip, rec = correct_raw(obs, clip3, {"wb": 1 / LIGHT_W}, model, ppc=10.0)
    assert rec.sum() > 0.8 * (clip3.sum(-1) <= 2)[clip3.any(-1)].sum()
    assert (clip == (clip3.any(-1) & ~rec)).all() and clip.sum() < 0.1 * clip3.any(-1).sum()
    assert (out[rec][:, 1] > out[rec][:, 0]).mean() > 0.95           # 되살린 곳은 초록 (흰색 아님)
    plants, mask = plant_metrics(out, 10.0, clip=clip, recovered=rec)
    p = max(plants, key=lambda q: q["area_cm2"])
    assert abs(p["area_cm2"] - 36.0) < 2.0 and p["recon_frac"] > 0.2 and p["glare_frac"] >= p["recon_frac"]


def _leaf_on_soil():
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    n = 120
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    true[30:90, 30:90] = _sunlit_leaf(60, seed=1)[0]
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    return clip3, correct_raw(obs, clip3, {"wb": 1 / LIGHT_W}, Model("linear", np.eye(3)), ppc=10.0)


def test_correct_raw_fills_white_leaf_glare():
    """세 채널이 다 포화된 잎 위 반사 덩어리: 주변 잎 색(초록)으로 채워 하얗지 않게. 보기용이라 색을 모르는 픽셀로 남김."""
    clip3, (out, _, clip, rec) = _leaf_on_soil()
    core = clip3.all(-1)
    assert core.sum() > 10
    assert (out[core].min(-1) < 0.95).all()                                   # 더는 흰색이 아님
    assert (out[core][:, 1] > out[core][:, 0]).all() and (out[core][:, 1] > out[core][:, 2]).all()
    assert clip[core].all() and not rec[core].any()


def test_unknown_pixels_never_feed_color():
    """색을 모르는 픽셀(clip)은 보기용으로 무엇을 채우든 면적·색 지표가 그대로여야 한다."""
    _, (out, _, clip, rec) = _leaf_on_soil()
    odd = out.copy()
    odd[clip] = (1.0, 0.0, 1.0)                                               # 채운 색을 엉뚱하게 바꿔도
    p1 = max(plant_metrics(out, 10.0, clip=clip, recovered=rec)[0], key=lambda q: q["area_cm2"])
    p2 = max(plant_metrics(odd, 10.0, clip=clip, recovered=rec)[0], key=lambda q: q["area_cm2"])
    for k in ("area_cm2", "L", "a", "b", "hue", "glare_frac", "recon_frac"):
        assert p1[k] == p2[k], k


def test_recovered_pixels_never_feed_color():
    """되살린 픽셀(rec)은 잎 면적에만 들어가고 색 지표는 센서가 직접 잰 픽셀로만 낸다 (되살린 색은 짐작값)."""
    _, (out, _, clip, rec) = _leaf_on_soil()
    assert rec.sum() > 100
    odd = out.copy()
    odd[rec] = odd[rec] * np.array([1.3, 0.9, 0.7], np.float32)                # 되살린 색을 노랗게 바꿔도
    p1 = max(plant_metrics(out, 10.0, clip=clip, recovered=rec)[0], key=lambda q: q["area_cm2"])
    p2 = max(plant_metrics(odd, 10.0, clip=clip, recovered=rec)[0], key=lambda q: q["area_cm2"])
    for k in ("L", "a", "b", "R", "G", "B", "dgci", "hue", "area_cm2", "glare_frac"):
        assert p1[k] == p2[k], k
    assert p1["recon_frac"] > 0.2


def test_correct_raw_neutral_for_perlite():
    """잎이 아닌 포화(펄라이트): 초록만 포화면 남은 빨강·파랑으로 밝기를 맞춘 무채색 (순백이 아님). 세 채널 포화만 흰색."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    W = np.diag([0.8, 0.4, 0.8])                     # 보정: 빛의 색 = 카메라 (0.25, 0.5, 0.25) → 흰색
    n = 80
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    d = np.hypot(*np.mgrid[:n, :n] - 40)
    true[d < 12] = (0.6, 1.2, 0.6)                   # 무채색 알갱이: 초록만 포화
    true[d < 4] = (1.2, 2.4, 1.2)                    # 한가운데는 세 채널 포화
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    out, _, clip, rec = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", W), ppc=10.0)
    ring = (d < 12) & (d >= 4)
    assert np.allclose(out[ring], linear_to_srgb(0.48), atol=0.01)            # 0.6×0.8 = 1.2×0.4 = 0.48
    assert (out[d < 4] == 1.0).all()
    assert clip[d < 12].all() and not rec.any()


def test_big_blob_away_from_plants_not_green():
    """식물에서 떨어진 큰 포화 덩어리(손 등): 잎 색으로 되살리거나 채우지 않고 따뜻한 흰색으로 (11/02 사진의 손이 초록이 됨)."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    from chartcal.plant import exg_mask
    n = 160
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    true[20:80, 20:80] = _sunlit_leaf(60, seed=2)[0]                          # 식물
    hand = np.hypot(*(np.mgrid[:n, :n] - 125)) < 14                           # 식물에서 4 cm 떨어진 6 cm² 반사
    true[hand] = (1.0, 1.5, 0.56)                                             # 피부: 빨강·초록 포화
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    out, _, clip, rec = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", np.diag([0.8, 0.4, 0.8])), ppc=10.0)
    assert not rec[hand].any() and clip[hand].all() and not exg_mask(out[hand], 0.08).any()
    r, g, b = out[hand].mean(0)
    assert r > g > b


def test_neutral_two_channels_not_pink():
    """빨강·초록이 포화되고 파랑만 남은 따뜻한 흰 알갱이 (TG-7 11/03 실제 값): 초록만 무채색 기준으로 채우면 분홍이 됨
    → 두 채널을 함께 정해 보정 후 가장 옅은 색 = 베이지 (빨강 > 초록 > 파랑)."""
    from chartcal.correct import Model
    from chartcal.recover import neutral
    W = np.array([[0.696, -0.138, 0.001], [-0.155, 0.325, -0.128], [-0.003, -0.117, 0.508]])   # 그 사진의 joint 보정
    lin = np.array([[[1.0, 1.0, 0.931]]], np.float32)
    out, m = neutral(lin, np.array([[[True, True, False]]]), np.ones((1, 1), bool), Model("linear", W))
    y = out[0, 0].astype(np.float64) @ W
    assert m.all() and (out[0, 0, :2] >= 1).all() and out[0, 0, 2] == np.float32(0.931)
    assert y[0] > y[1] > y[2]


def test_correct_raw_fills_chart_from_live_channels():
    """차트 창은 규격(6×4)대로 칸을 나눠 칸마다 한 색 (보기용). 포화 칸은 기준색으로 덮지 않고 날아간 채널만 채운다:
    세 채널이 다 날아간 칸은 잴 수 없어 기준색, 그늘진 칸(살아 있는 채널이 10% 어두움)은 10% 어둡게 보인다.
    칸 안에 옆 칸 색 줄(칸 격자가 어긋난 자리)이 있어도 그 칸 색 하나로 칠해진다."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    quad = np.float32([[60, 40], [240, 50], [235, 170], [55, 160]])            # 살짝 기운 차트 (A1, F1, F4, A4 쪽)
    H = cv2.getPerspectiveTransform(_DST, quad)
    k = 0.4                                                                    # 보정 = 0.4 × 카메라 (2.5배 과노출)
    cam = ref.REF_LIN / k
    shade = ref.NAMES.index("A2")                                              # 주황: R만 포화, G·B는 살아 있음
    cam[shade] *= 0.9
    grid = np.repeat(np.repeat(cam.reshape(ref.ROWS, ref.COLS, 3), CELL, 0), CELL, 1).astype(np.float32)
    obs = cv2.warpPerspective(grid, H, (300, 200), flags=cv2.INTER_NEAREST, borderValue=(0.2, 0.2, 0.2))
    obs[30:38, 40:48] = 5.0                                                    # 차트 밖 반짝임 (세 채널 포화)
    mid = np.float32([[[(c + 0.5) * CELL, (r + 0.5) * CELL]] for r in range(ref.ROWS) for c in range(ref.COLS)])
    x, y = cv2.perspectiveTransform(mid, H).reshape(-1, 2).round().astype(int).T
    obs[y[shade] - 6:y[shade] + 6, x[shade] + 4:x[shade] + 6] = cam[ref.NAMES.index("A3")]   # 주황 칸 안 파랑 줄
    clip3 = obs >= 1
    obs = np.minimum(obs, 1).astype(np.float32)
    out, _, clip, _ = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", k * np.eye(3)), quad=quad)
    sat = clip3[y, x]
    assert sat.all(1).sum() >= 2 and (sat.any(1) & ~sat.all(1)).sum() >= 3 and sat[shade].any() and not sat[shade].all()
    want = ref.REF_LIN.copy()
    want[shade] *= 0.9                                                         # 측정된 그늘이 그대로 보임
    assert np.abs(out[y, x] - linear_to_srgb(want)).max() < 1e-3
    band = out[y[shade] - 6:y[shade] + 6, x[shade] + 4:x[shade] + 6].reshape(-1, 3)
    assert np.abs(band - linear_to_srgb(want[shade])).max() < 1e-3                # 줄도 주황 칸 색
    assert (clip[y, x] == sat.any(1)).all() and (out[33, 43] == 1.0).all()


def _tiff_with_exif(path, endian="<"):
    """ORF처럼 TIFF 구조 + EXIF IFD를 가진 최소 파일 (ORF 머리말 'IIRO' 흉내)."""
    e = endian
    model, when = b"TG-7\0", b"2026:11:03 07:59:52\0"
    ifd0_at, exif_at = 8, 8 + 2 + 2 * 12 + 4
    data_at = exif_at + 2 + 4 * 12 + 4
    m_at, t_at = data_at, data_at + len(model)
    exp_at, fn_at = t_at + len(when), t_at + len(when) + 8
    out = (b"II" if e == "<" else b"MM") + b"RO" + struct.pack(e + "I", ifd0_at)
    out += struct.pack(e + "H", 2)
    out += struct.pack(e + "HHII", 0x0110, 2, len(model), m_at)
    out += struct.pack(e + "HHII", 0x8769, 4, 1, exif_at)
    out += struct.pack(e + "I", 0)
    out += struct.pack(e + "H", 4)
    out += struct.pack(e + "HHII", 0x9003, 2, len(when), t_at)
    out += struct.pack(e + "HHII", 0x829A, 5, 1, exp_at)
    out += struct.pack(e + "HHII", 0x829D, 5, 1, fn_at)
    out += struct.pack(e + "HHI", 0x8827, 3, 1) + struct.pack(e + "H", 160) + b"\0\0"
    out += struct.pack(e + "I", 0)
    out += model + when + struct.pack(e + "II", 1, 640) + struct.pack(e + "II", 20, 10)
    path.write_bytes(out)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_raw_exif(tmp_path, endian):
    _tiff_with_exif(tmp_path / "a.orf", endian)
    ex = read_exif(tmp_path / "a.orf")
    assert ex["model"] == "TG-7" and ex["time"] == datetime(2026, 11, 3, 7, 59, 52)
    assert ex["exposure_s"] == pytest.approx(1 / 640) and ex["fnumber"] == 2.0 and ex["iso"] == 160


def test_raw_patch_any_clip_excludes_patch():
    """RAW 포화 마스크가 칸 안에 조금(> 1%)이라도 있으면 그 칸은 통째로 포화로 본다."""
    quad = _DST.astype(np.float64) + 10
    img = np.full((ref.ROWS * CELL + 20, ref.COLS * CELL + 20, 3), 0.5, np.float32)
    clip = np.zeros(img.shape[:2], bool)
    clip[10 + 25:10 + 29, 10 + 25:10 + 29] = True            # A1 칸 가운데 4×4 px (샘플링 영역의 1.8%)
    rgb, std, c = sample_patches(img, quad, clip)
    assert c[0] == 1.0 and (c[1:] == 0).all() and np.allclose(rgb, 0.5)


def _joint_case(n=8, seed=0):
    rng = np.random.default_rng(seed)
    light = rng.uniform(0.3, 1.0, (n, 1)) * rng.uniform(0.75, 1.25, (n, 3))   # 사진마다 빛의 세기·색
    rgbs, clips = [], []
    for f in range(n):
        raw = (ref.REF_LIN @ CAM.T) * light[f] * rng.uniform(1.6, 3.0)     # 노출 과다: 밝은 칸은 1을 넘음
        raw = raw * (1 + rng.normal(0, 0.005, raw.shape))
        clips.append((raw >= 1).any(1).astype(float))
        rgbs.append(linear_to_srgb(np.clip(raw, 0, 1)))
    return rgbs, clips


def test_joint_recovers_colors_despite_clipping():
    """카메라는 그대로, 빛만 바뀌는 가상 타임랩스: 밝은 칸이 여럿 포화돼도 남은 칸으로 기준색을 되찾는다."""
    rgbs, clips = _joint_case()
    assert min((np.asarray(c) == 0).sum() for c in clips) < 20       # 실제로 칸이 포화된 사진이 있음
    models, de_after, de_loo, _ = evaluate_joint(rgbs, clips)
    ok = np.array(clips) == 0                                        # 포화된 칸은 측정값부터 틀려서 비교에서 뺌
    assert all(m is not None for m in models)
    assert de_after[ok].mean() < 0.6 and np.nanmean(de_loo) < 1.0


def test_joint_few_patches_frame():
    """칸이 3개만 남은 사진도(한낮 과노출) 행렬은 다른 사진에서 빌리고 이득 3개만 맞춘다."""
    rgbs, clips = _joint_case()
    clips[0] = np.ones(len(ref.NAMES))
    clips[0][[ref.NAMES.index(n) for n in ("D4", "A3", "D2")]] = 0
    M, G = fit_joint(rgbs, clips)
    m = joint_models(M, G)[0]
    ok = np.asarray(_joint_case()[1][0]) == 0
    from chartcal.correct import delta_e
    from chartcal.color import srgb_to_linear
    assert np.mean(delta_e(m.apply_lin(srgb_to_linear(rgbs[0])))[ok]) < 1.5


def test_chart_fill_keeps_clipped_white_neutral():
    """세 채널이 다 날아간 흰 칸: 칸 밝기를 낮게 잡아도(그늘 기울기 0.5) 날아간 채널이 모두 포화 수준 이상이 되게
    밝기를 올려, 화이트밸런스를 거쳐도 분홍이 되지 않는다 (몇 채널만 포화 수준에 남으면 센서 값 (1,1,1) → 분홍)."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    quad = np.float32([[60, 40], [240, 50], [235, 170], [55, 160]])
    H = cv2.getPerspectiveTransform(_DST, quad)
    gain = np.array([0.8, 0.4, 0.6]) / 1.5                                    # 보정 = 카메라 × 채널 이득 (초록이 가장 예민)
    cam = ref.REF_LIN / gain
    grid = np.repeat(np.repeat(cam.reshape(ref.ROWS, ref.COLS, 3), CELL, 0), CELL, 1).astype(np.float32)
    obs = cv2.warpPerspective(grid, H, (300, 200), flags=cv2.INTER_NEAREST, borderValue=(0.2, 0.2, 0.2))
    clip3 = obs >= 1
    obs = np.minimum(obs, 1).astype(np.float32)
    white = ref.NAMES.index("A4")
    light = np.ones(len(ref.NAMES))
    light[white] = 0.5
    out, *_ = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", np.diag(gain), light), quad=quad)
    c = cv2.perspectiveTransform(np.float32([[[(white % ref.COLS + 0.5) * CELL, (white // ref.COLS + 0.5) * CELL]]]), H)
    x, y = c.reshape(2).round().astype(int)
    assert clip3[y, x].all() and np.ptp(out[y, x]) < 0.02 and out[y, x].min() > 0.7


def _clipped_series(expo, grad=None, seed=3):
    """사진마다 노출이 다른 가상 RAW 차트 → (rgbs, clips, 칸·채널별 포화, 참 카메라 값(차트 가운데 빛)).
    grad[f]: 그 사진의 차트 안 빛 = 1 + grad·열 (그늘 경계)."""
    from chartcal.correct import cell_xy
    rng = np.random.default_rng(seed)
    x, _ = cell_xy()
    rgbs, clips, chans, trues = [], [], [], []
    for f, e in enumerate(expo):
        light = np.ones(3) if f == 0 else rng.uniform(0.8, 1.2, 3)
        true = (ref.REF_LIN @ CAM.T) * light * e
        obs = true * (1 + (0 if grad is None else grad[f]) * x)[:, None] * (1 + rng.normal(0, 0.003, true.shape))
        sat = obs >= 1
        chans.append(sat.astype(float))
        clips.append(sat.any(1).astype(float))
        rgbs.append(linear_to_srgb(np.clip(obs, 0, 1)))
        trues.append(true)
    return rgbs, clips, chans, trues


def test_joint_fills_clipped_patches_from_live_channels():
    """한낮처럼 칸 대부분이 포화된 사진(완전 정상 칸 2개): 정상 칸만 쓰면 보정할 수 없지만, 포화 칸의 살아 있는
    채널을 쓰면(날아간 채널은 '관측값 이상'으로 채움) 그 사진도 보정되고, 포화됐던 칸까지 24칸 모두 기준색에 맞는다."""
    from chartcal.correct import JOINT_MIN, delta_e, evaluate_joint, fit_joint_filled
    rgbs, clips, chans, trues = _clipped_series([8.0, 1.3, 1.6, 1.9, 2.2, 2.5])
    assert (clips[0] == 0).sum() < JOINT_MIN and (np.asarray(chans[0]) == 0).sum() >= 3 * JOINT_MIN
    assert joint_models(*fit_joint(rgbs, clips))[0] is None                # 예전 방식: 칸이 모자라 보정 못 함
    M, G, AB = fit_joint_filled(rgbs, clips, chans)
    for m, true in zip(joint_models(M, G, AB), trues):
        assert m is not None and np.mean(delta_e(m.apply_lin(true))) < 0.8
    assert np.abs(AB).max() < 0.02                                         # 빛이 고른 차트: 기울기 없음
    _, _, de_loo, _ = evaluate_joint(rgbs, clips, chans)
    assert np.isfinite(de_loo[0]).any() and np.nanmean(de_loo) < 1.0


@pytest.mark.parametrize("expo", [[1.2, 1.3, 1.6, 1.9, 2.2, 2.5],          # 밝은 칸 여럿 포화
                                  [0.3, 0.35, 0.4, 0.45, 0.5, 0.55]])     # 포화 없음 (기울기만으로도 반복이 이어져야)
def test_joint_chart_shade_gradient(expo):
    """차트 한쪽만 그늘진 사진(열마다 12%, 양 끝 ±30%): 빛 기울기를 같이 맞춰, 그 사진의 보정(차트 가운데 빛)이
    끌려가지 않고 다른 사진의 기울기는 0으로 남는다."""
    from chartcal.correct import delta_e, fit_joint_filled
    rgbs, clips, chans, trues = _clipped_series(expo, grad=[0.12, 0, 0, 0, 0, 0], seed=5)
    M, G, AB = fit_joint_filled(rgbs, clips, chans)
    models = joint_models(M, G, AB)
    assert AB[0, 0] == pytest.approx(0.12, abs=0.02) and np.abs(AB[1:]).max() < 0.02
    assert max(np.mean(delta_e(m.apply_lin(t))) for m, t in zip(models, trues)) < 0.4
    assert np.ptp(models[0].cell_light) > 0.45


def test_hue_ignores_glare_and_shading():
    leaf = np.array([0.20, 0.32, 0.06])
    h = hue_deg(leaf)
    assert 70 < h < 100                                              # 연두
    for k, s in ((0.3, 0.0), (1.0, 0.25), (2.0, 0.5)):              # 그늘(배율)·반사(흰빛 더함)
        assert hue_deg(leaf * k + s) == pytest.approx(h, abs=1e-6)


def _scene(ppc=20):
    """흙 위 잎 하나: 잎 가운데와 끝에 반사(포화), 흙 위에 펄라이트(포화)."""
    img = np.zeros((200, 300, 3), np.float32)
    img[:] = (0.35, 0.25, 0.18)                                      # 흙 (sRGB)
    leaf = np.zeros((200, 300), np.uint8)
    cv2.ellipse(leaf, (130, 100), (80, 35), 0, 0, 360, 1, -1)
    img[leaf.astype(bool)] = (0.55, 0.70, 0.30)
    glare, perlite = np.zeros((200, 300), np.uint8), np.zeros((200, 300), np.uint8)
    cv2.circle(glare, (120, 100), 14, 1, -1)                        # 잎 안의 반사
    cv2.circle(glare, (200, 100), 18, 1, -1)                        # 잎 끝 반사 (잎 가장자리까지)
    cv2.circle(perlite, (260, 170), 6, 1, -1)                       # 흙 위 펄라이트
    clip = (glare.astype(bool) & leaf.astype(bool)) | perlite.astype(bool)
    img[clip] = 1.0
    return img, clip, leaf.astype(bool), ppc


def test_glare_counted_as_leaf_not_perlite():
    img, clip, leaf, ppc = _scene()
    add = glare_on_leaf(leaf & ~clip, clip, ppc)
    assert add[100, 120] and add[100, 205] and not add[170, 260]


def test_plant_metrics_glare():
    img, clip, leaf, ppc = _scene()
    plants, mask = plant_metrics(img, ppc, clip=clip)
    p = max(plants, key=lambda q: q["area_cm2"])
    assert p["area_cm2"] == pytest.approx(leaf.sum() / ppc ** 2, rel=0.03)    # 반사 부분도 잎 면적
    assert 0.1 < p["glare_frac"] < 0.4
    assert p["L"] < 80                                               # 하얀 반사가 색 평균에 안 섞임


def test_over_white_leaf_keeps_hue_and_area():
    """센서는 안 포화됐는데 보정 뒤 흰색을 넘은 해 든 잎 (차트가 그늘이라 노출 배율이 큼, TG-7 2차 11/22 15시):
    채널마다 1에서 자르면 R = G = 1이 되어 흰빛 노랑·잎에서 빠짐 → 색상을 지켜 눌러 담고 잎(rec)으로, 색 지표에서는 뺌.
    잎이 아닌 흰 알갱이(펄라이트)는 그대로 무채색, 잎으로 안 셈."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    from chartcal.plant import exg_mask
    n = 120
    leaf_lin = np.array([0.20, 0.30, 0.08], np.float32)                     # 보정 후 잎 색 (선형)
    true = np.broadcast_to(np.array([0.02, 0.015, 0.01], np.float32), (n, n, 3)).copy()
    true[20:100, 20:100] = leaf_lin / 6                                     # 잎 (그늘), 카메라 값
    sun = np.zeros((n, n), bool)
    sun[45:75, 45:75] = True                                                # 해 든 자리: 5배 밝음 → 보정 뒤 G 1.5
    true[sun] *= 5
    grain = np.hypot(*(np.mgrid[:n, :n] - 110)) < 3                         # 흙 위 흰 알갱이: 보정 뒤 1.2
    true[grain] = 1.2 / 6
    obs, clip3 = true.astype(np.float32), np.zeros((n, n, 3), bool)         # 센서 포화 없음
    out, ref_lin, clip, rec = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", 6 * np.eye(3)), ppc=10.0)
    assert (ref_lin[sun].max(-1) > 1).all() and not clip.any()
    h_sun, h_leaf = hue_deg(out[sun]).mean(), hue_deg(linear_to_srgb(leaf_lin)[None])[0]
    assert abs(h_sun - h_leaf) < 3 and exg_mask(out[sun], 0.08).all()      # 흰빛 노랑이 아니라 잎 색상
    assert rec[sun].all() and not rec[grain].any()
    plants, mask = plant_metrics(out, 10.0, clip=clip, recovered=rec)
    assert len(plants) == 1 and abs(plants[0]["area_cm2"] - 64) < 1          # 해 든 자리도 면적에
    p = plants[0]
    assert p["glare_frac"] > 0.1                                              # 반사 비율에 들어가 색 맞춤 기준에서 빠짐
    from chartcal.color import srgb_to_lab_d50
    L_shade = srgb_to_lab_d50(linear_to_srgb(leaf_lin)[None])[0, 0]
    assert abs(p["L"] - L_shade) < 1                                          # 색 지표는 그늘 잎만 (눌러 담은 값 안 씀)


def test_steady_scale_replaces_single_jump_keeps_step():
    """한 장만 튄 px/cm는 앞뒤 중앙값으로 (TG-7 2차 11/22 15시 +4.7%), 카메라를 옮긴 계단(여러 장 이어짐)은 그대로."""
    from types import SimpleNamespace as NS
    from chartcal.pipeline import _steady_scale
    vals = [34.7, 34.9, 34.6, 36.4, 34.8, 34.7, 38.0, 38.1, 37.9, 38.0]
    fr = [NS(time=datetime(2026, 11, 22, 7 + i), name=str(i), flags=[],
             det=NS(px_per_cm=v, scale_src="window")) for i, v in enumerate(vals)]
    _steady_scale(fr)
    got = [f.det.px_per_cm for f in fr]
    assert abs(got[3] - 34.75) < 0.15 and fr[3].flags and "이웃" in fr[3].det.scale_src
    assert got[6:] == vals[6:] and got[:3] == vals[:3]
    assert sum(bool(f.flags) for f in fr) == 1
