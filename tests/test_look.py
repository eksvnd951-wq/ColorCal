"""식물 색 맞춤(look.py), 잎 위 반짝임 채우기, 보라 번짐 지우기를 가상 데이터로 검증."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from chartcal import look
from chartcal.color import linear_srgb_to_lab_d50, linear_to_srgb
from chartcal.plant import plant_metrics

PPC = 20.0
LEAF = np.array([0.10, 0.20, 0.03])                  # 보정된 선형 sRGB 잎 색 (연두, L* ≈ 48)


def _plant(sun=0.0, sheen=0.0, color=LEAF, n=160):
    """흙 위 타원 잎 하나 (보정된 선형 sRGB). 잎맥 같은 잔결은 모든 사진에서 같은 무늬.
    sun·sheen > 0이면 오른쪽 절반만 햇빛: 밝기 ×(1+sun), 흰빛(반사) sheen을 더함 — 경계가 또렷한 '되살린 얼룩'."""
    yy, xx = np.mgrid[:n, :n]
    leaf = ((xx - 80) / 60.0) ** 2 + ((yy - 80) / 35.0) ** 2 < 1
    tex = 1 + 0.08 * np.sin(xx / 2.5) * np.cos(yy / 3.5)                 # 고정 잔결
    img = np.broadcast_to(np.array([0.06, 0.045, 0.03]), (n, n, 3)).copy()
    sunlit = leaf & (xx >= 80)
    k = np.where(sunlit, 1 + sun, 1.0)[..., None]
    img[leaf] = (color * tex[..., None] * k)[leaf] + np.where(sunlit, sheen, 0.0)[leaf][:, None]
    return img.astype(np.float32), leaf


def _frame(img, day, hour):
    plants, _, labels = plant_metrics(linear_to_srgb(img), PPC, labels=True)
    look.stats(img, labels, plants, PPC)
    return SimpleNamespace(time=datetime(2026, 11, day, hour), plants=plants, props={}, flags=[], img=img,
                           labels=labels)


def _lab(img, mask):
    return linear_srgb_to_lab_d50(img[mask].astype(np.float64))


def _inner(leaf):
    import cv2
    return cv2.erode(leaf.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def test_look_matches_same_day_reference_without_seam():
    """햇빛 받은 쪽(밝고 옅은 얼룩)이 있는 12시 식물 → 같은 날 10시 기준 식물 색에 맞춤: 평균 색이 기준과 같고,
    해 든 쪽·그늘 쪽 경계(얼룩 테두리)가 사라지며, 잎맥 같은 잔결은 남는다."""
    ref_img, leaf = _plant()
    sun_img, _ = _plant(sun=0.6, sheen=0.04)
    ref, sun = _frame(ref_img, 5, 10), _frame(sun_img, 5, 12)
    look.assign_targets([ref, sun], lambda f: f.time.hour == 10)
    assert sun.plants[0]["look_refs"] == 1 and "식물 1/1개: 같은 날 1개, 기준 1장" in sun.props["look"]
    out = look.apply(sun.img, sun.labels, sun.plants, PPC)
    m = _inner(leaf)
    xx = np.mgrid[:160, :160][1]
    before, after, target = _lab(sun_img, m), _lab(out, m), _lab(ref_img, m)
    step = lambda lab, mk: lab[(xx[mk] >= 82)][:, 0].mean() - lab[(xx[mk] < 78)][:, 0].mean()
    assert step(before, m) > 8                                            # 맞추기 전: 해 든 쪽이 L* 8 넘게 밝음
    assert abs(step(after, m)) < 2.0                                      # 맞춘 뒤: 경계가 거의 없음
    assert np.linalg.norm(after.mean(0) - target.mean(0)) < 1.5           # 평균 색이 기준 식물과 같음
    hf = lambda lab: lab[:, 0] - np.convolve(lab[:, 0], np.ones(25) / 25, "same")
    left = xx[m] < 78                                                     # 그늘 쪽 잔결은 기준과 같은 무늬로 남음
    assert np.corrcoef(hf(after[left]), hf(target[left]))[0, 1] > 0.8
    outside = ~leaf
    assert np.allclose(out[outside], sun_img[outside])                    # 식물 밖은 그대로


def test_look_lifts_one_sided_shade():
    """잎 하나만 그늘진(해 반대쪽으로 선 어린 잎) 식물: 평균·퍼짐만 맞추면 그 잎이 어둡게 남는다 (TG-7 11/03 14시).
    굵은 밝기 분포 모양까지 맞춰 그늘진 잎이 나머지와 같은 밝기가 되고, 빛의 양 배율이라 색이 회색으로 바래지 않는다."""
    ref_img, leaf = _plant()
    n = 160
    yy, xx = np.mgrid[:n, :n]
    tex = 1 + 0.08 * np.sin(xx / 2.5) * np.cos(yy / 3.5)
    shade = leaf & (xx < 45)                                              # 왼쪽 잎 끝 (잎 넓이의 약 1/4)
    img = ref_img.copy()
    img[leaf] = (LEAF * tex[..., None] * np.where(shade, 0.45, 1.3)[..., None])[leaf]
    ref, f = _frame(ref_img, 5, 10), _frame(img, 5, 14)
    look.assign_targets([ref, f], lambda f: f.time.hour == 10)
    out = look.apply(f.img, f.labels, f.plants, PPC)
    m = _inner(leaf)
    lab = linear_srgb_to_lab_d50(out.reshape(-1, 3).astype(np.float64)).reshape(out.shape)
    sh, rest = m & (xx < 38), m & (xx > 52)                               # 그늘 경계에서 떨어진 곳끼리
    before = linear_srgb_to_lab_d50(img.reshape(-1, 3).astype(np.float64)).reshape(img.shape)
    assert before[rest][:, 0].mean() - before[sh][:, 0].mean() > 15        # 맞추기 전: 그늘진 잎이 L* 20쯤 어두움
    assert abs(lab[rest][:, 0].mean() - lab[sh][:, 0].mean()) < 3          # 맞춘 뒤: 거의 같음
    chroma = lambda x: np.hypot(x[:, 1], x[:, 2]).mean()
    assert chroma(lab[sh]) > 0.85 * chroma(lab[rest])                      # 밝힌 잎도 색이 그대로 (회색 아님)


def test_look_brightens_dark_leaf_tip_with_leaf():
    """그늘진 잎 끝이 너무 어두워(초록 sRGB < MIN_G) 식물 판정에서 빠져도, 같은 날 기준 사진에서 잎이 있던 자리라 색 맞춤에
    함께 들어가 잎 나머지와 같이 밝아진다 (TG-7 11/03 14시: 끝만 빠져 혼자 어둡게 남았음). 잎에 붙은 초록빛 흙(잎을 거쳐 온
    빛, 기준 사진에서는 흙)과 흙 위 작은 초록 점은 넣지 않는다."""
    from chartcal.plant import MIN_G
    ref_img, leaf = _plant()
    n = 160
    yy, xx = np.mgrid[:n, :n]
    tip = leaf & (xx < 40)                                                # 왼쪽 잎 끝
    img = ref_img.copy()
    img[leaf] = img[leaf] * 1.3
    img[tip] = ref_img[tip] * 0.15                                        # 아주 어두운 그늘
    shadow = ~leaf & (yy >= 112) & (yy < 124) & (xx >= 70) & (xx < 95)     # 잎 아래쪽에 붙은 초록빛 흙
    img[shadow] = LEAF * 0.15
    speck = (np.abs(yy - 145) < 2) & (np.abs(xx - 20) < 2)                 # 흙 위 작은 초록 점 (식물과 떨어짐)
    img[speck] = LEAF * 0.15
    assert (linear_to_srgb(img[tip])[:, 1] < MIN_G).all()                 # 식물 판정 하한보다 어두움
    ref, f = _frame(ref_img, 5, 10), _frame(img, 5, 14)
    assert (f.labels[tip] == 0).mean() > 0.9                              # 식물 판정에서는 빠짐
    look.assign_targets([ref, f], lambda f: f.time.hour == 10)
    support = look.support_labels(f.plants, f.labels, PPC)                # 파이프라인(render_look)과 같게
    labels = look.with_shaded_tips(f.labels, linear_to_srgb(f.img), PPC, support=support)
    assert (labels[tip] == f.plants[0]["label"]).mean() > 0.9             # 잎 끝은 식물로 들어감
    import cv2
    far = cv2.distanceTransform((~leaf).astype(np.uint8), cv2.DIST_L2, 3) > look.SUPPORT_CM * PPC + 1.5
    assert shadow[far].sum() > 100 and not (labels[shadow & far] > 0).any()  # 기준 잎 자리(+여유) 밖 초록빛 흙은 안 들어감
    assert not labels[speck].any()                                            # 흙 위 작은 초록 점도
    out = look.apply(f.img, labels, f.plants, PPC, leaf=(labels > 0) & (f.labels == 0))   # 더한 잎 끝은 확실한 잎
    lab = linear_srgb_to_lab_d50(out.reshape(-1, 3).astype(np.float64)).reshape(out.shape)
    m = _inner(leaf)
    t, rest = m & (xx < 34), m & (xx > 50)
    before = linear_srgb_to_lab_d50(img.reshape(-1, 3).astype(np.float64)).reshape(img.shape)
    assert before[rest][:, 0].mean() - before[t][:, 0].mean() > 25
    assert lab[rest][:, 0].mean() - lab[t][:, 0].mean() < 8                # 끝도 잎과 같이 밝아짐
    assert np.allclose(out[shadow & far], img[shadow & far])               # 잎 그늘의 초록빛 흙은 그대로 (밝은 점 없음)


def test_look_softens_deep_shadow(monkeypatch):
    """기준 잎에도 자연스러운 명암(×0.85–1.15)이 있을 때, 햇빛 사진에서 잎 끝 일부에만 깊은 그늘(×0.35)이 지면
    선형 맞춤만으로는 그늘이 다른 잎보다 어둡게 남는다. 목표 분포에서 먼 색을 더 당겨(soften) 차이를 줄인다."""
    n = 160
    yy, xx = np.mgrid[:n, :n]
    shade_field = 0.85 + 0.3 * (xx - 20) / 120.0
    ref_img, leaf = _plant()
    ref_img[leaf] = (ref_img * shade_field[..., None])[leaf]
    img = ref_img.copy()
    deep = leaf & (xx > 122)                                              # 오른쪽 잎 끝 (약 12%)
    img[deep] = img[deep] * 0.35
    ref, f = _frame(ref_img, 5, 10), _frame(img, 5, 14)
    look.assign_targets([ref, f], lambda f: f.time.hour == 10)
    m = _inner(leaf)
    lab = lambda o: linear_srgb_to_lab_d50(o.reshape(-1, 3).astype(np.float64)).reshape(o.shape)
    near = m & (xx > 100) & (xx <= 115)                                   # 그늘 바로 옆 (같은 잎)
    gap = lambda o: lab(o)[near][:, 0].mean() - lab(o)[m & (xx > 127)][:, 0].mean()
    with_soft = gap(look.apply(f.img, f.labels, f.plants, PPC))
    monkeypatch.setattr(look, "soften", lambda lf, tgt: lf)
    without = gap(look.apply(f.img, f.labels, f.plants, PPC))
    assert without > 6 and with_soft < 0.7 * without                     # 그늘 차이가 30% 넘게 줄어듦


def test_leaf_glare_in_support_recovers_tip_not_perlite():
    """해 든 잎 끝의 포화가 바로 옆 펄라이트 포화와 한 덩어리로 이어져 '잎에 붙은 반사'로 안 잡히면 무채색(갈색·분홍)으로
    채워진다 (TG-7 11/04 14시). 같은 날 기준 사진의 잎 자리 안이면 잎으로 되살려 초록이 되고, 펄라이트는 그대로."""
    from chartcal.correct import Model
    from chartcal.pipeline import _leaf_glare_in_support
    n, ppc = 120, 10.0
    yy, xx = np.mgrid[:n, :n]
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    leaf = ((xx - 55) / 40.0) ** 2 + ((yy - 60) / 14.0) ** 2 < 1
    c = np.array([0.25, 0.65, 0.10], np.float32)
    true[leaf] = c * 0.9
    tip = leaf & (xx > 82)
    true[tip] = c * 1.9                                                   # 해 든 잎 끝: 초록만 포화
    perl = (((xx - 103) ** 2 + (yy - 60) ** 2) < 10 ** 2) & ~leaf          # 잎 끝에 닿은 펄라이트
    true[perl] = (0.6, 1.2, 0.6)
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    model = Model("linear", np.eye(3))
    clip = clip3.any(-1)
    rec = np.zeros(clip.shape, bool)
    out = linear_to_srgb(obs).astype(np.float32)          # 실제 사진에서 생긴 상태: 잎 끝·펄라이트 포화가 한 덩어리라
    out[clip] = linear_to_srgb(np.float32(0.62))          # 잎으로 안 되살리고 무채색으로 채움
    labels = (leaf & ~clip).astype(np.int32)
    stone = (((xx - 55) ** 2 + (yy - 40) ** 2) < 6 ** 2) & ~leaf               # 잎이 움직여 옛 잎 자리에 드러난 해 든 펄라이트
    true[stone] = (1.3, 1.3, 1.1)                                         # 빨강까지 포화
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    clip = clip3.any(-1)
    out = linear_to_srgb(obs).astype(np.float32)
    out[clip] = linear_to_srgb(np.float32(0.62))
    labels = (leaf & ~clip).astype(np.int32)
    support = (leaf | stone).astype(np.int32)                             # 기준 사진의 잎 자리 (그때는 잎이 돌을 덮었음)
    cor2, lab2 = _leaf_glare_in_support(out, labels, support, clip, rec, (obs, clip3, {"wb": np.ones(3)}, model), ppc)
    assert (lab2[tip] == 1).mean() > 0.95
    g = cor2[tip]
    assert ((g[:, 1] > g[:, 0] + 0.05) & (g[:, 1] > g[:, 2] + 0.05)).mean() > 0.9   # 초록 잎으로
    assert not lab2[perl].any() and np.allclose(cor2[perl], out[perl])               # 펄라이트는 그대로
    assert not lab2[stone].any() and np.allclose(cor2[stone], out[stone])            # 옛 잎 자리의 해 든 펄라이트도


def test_look_flattens_sun_patches_and_cast_shadow():
    """햇빛 사진의 잎 위 0.3–0.8 cm 무늬(해 든 둥근 자리·되살린 반사 얼룩, 다른 잎이 드리운 그림자 띠)는 분포만 맞추면
    절반쯤 남아 경계선 같은 얼룩으로 보인다 (TG-7 사용자 표시). 중간 무늬를 따로 줄여 거의 없애고, 기준 잎에도 있는
    큰 명암(왼쪽→오른쪽으로 밝아짐)은 남긴다."""
    import cv2
    n = 160
    yy, xx = np.mgrid[:n, :n]
    grad = (0.85 + 0.3 * (xx - 20) / 120.0)[..., None]
    ref_img, leaf = _plant()
    fine = 1 + 0.05 * np.sin(xx / 0.9) * np.cos(yy / 1.1)                # 잎 표면 결 (0.3 cm 이하)
    ref_img[leaf] = (LEAF * fine[..., None] * grad)[leaf]
    img = ref_img.copy()
    img[leaf] = img[leaf] * 1.15
    spots = np.zeros((n, n), bool)
    for cx, cy in ((50, 70), (100, 92), (118, 68)):
        spots |= ((xx - cx) ** 2 + (yy - cy) ** 2) < 6 ** 2                 # 지름 0.6 cm (PPC 20)
    spots &= leaf
    img[spots] = img[spots] * 1.5 + 0.02                                  # 해 든 자리 + 흰빛
    band = leaf & (np.abs((xx - 78) + 0.6 * (yy - 80)) < 5) & ~spots       # 그림자 띠 (폭 0.5 cm)
    img[band] = img[band] * 0.55
    ref, f = _frame(ref_img, 5, 10), _frame(img, 5, 14)
    look.assign_targets([ref, f], lambda f: f.time.hour == 10)
    out = look.apply(f.img, f.labels, f.plants, PPC)
    L = lambda o: linear_srgb_to_lab_d50(o.reshape(-1, 3).astype(np.float64)).reshape(o.shape)[..., 0]
    m = _inner(leaf)
    ring = lambda k: m & (cv2.dilate(k.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~k & ~spots & ~band
    contrast = lambda o, k: L(o)[k & m].mean() - L(o)[ring(k)].mean()
    for k in (spots, band):
        assert abs(contrast(out, k)) < 0.3 * abs(contrast(img, k))         # 무늬가 70% 넘게 줄어듦
    far = lambda o: L(o)[m & (xx > 120) & ~spots].mean() - L(o)[m & (xx < 40) & ~spots].mean()
    assert far(out) > 0.4 * far(ref_img)                                  # 기준 잎의 큰 명암은 남음
    assert abs(L(out)[m].mean() - L(ref_img)[m].mean()) < 1.5


def test_shaded_tip_with_other_day_leaf_area():
    """그날 기준 사진이 없으면(11/02 16시) 맞춤에 쓴 다른 날 기준 사진의 잎 자리 안에서 그늘진 잎 끝을 찾는다. 안 찾으면 잎
    나머지만 밝아져 끝이 각진 경계로 어둡게 남았다. 다른 날 잎 자리는 덜 맞으므로 더 초록인(TIP_EXG_NEAR) 픽셀만 넣고,
    잎 자리 밖은 잎만큼 초록이고 어두워도(트레이 아래 초록 매트) 넣지 않는다."""
    import cv2
    n = 160
    yy, xx = np.mgrid[:n, :n]
    img, leaf = _plant()
    srgb = linear_to_srgb(img)
    tip = leaf & (xx < 40)
    srgb[tip] = linear_to_srgb(LEAF * 0.15)                               # 아주 어두운 그늘진 잎 끝 (ExG ≈ 0.6, 잎 0.41)
    soil = ~leaf & (yy >= 112) & (yy < 124) & (xx >= 70) & (xx < 95)        # 초록빛 그늘진 흙 (ExG ≈ 0.3: 잎의 0.6배는 넘고 0.8배는 못 넘음)
    srgb[soil] = (0.16, 0.20, 0.10)
    mat = ~leaf & (xx > 132) & (np.abs(yy - 80) < 20)                     # 잎 끝에 닿은 초록 매트 (잎 자리 밖)
    srgb[mat] = linear_to_srgb(LEAF * 0.15)
    labels = (leaf & ~tip).astype(np.int32)
    support = (leaf | soil).astype(np.int32)                              # 다른 날 기준 사진의 잎 자리 (흙 띠까지 덮음)
    far = cv2.distanceTransform((~leaf).astype(np.uint8), cv2.DIST_L2, 3) > 2      # 잎 바로 옆 1–2 px는 흐림으로 섞임
    out = look.with_shaded_tips(labels, srgb, PPC, support=support, near_ids=[1])
    assert (out[tip] == 1).mean() > 0.9
    assert soil[far].sum() > 150 and not out[soil & far].any()
    assert not out[mat & far].any()
    same = look.with_shaded_tips(labels, srgb, PPC, support=support)       # 같은 날 잎 자리면 0.6배라 그 흙도 들어감
    assert (same[soil & far] == 1).mean() > 0.5
    # 식물로 잡힌 바닥 매트 조각: 기준 사진에서도 매트라 잎 자리가 매트 전체를 덮어도, 식물보다 크게 붙는 '잎 끝'은 안 넣음
    lab2 = labels.copy()
    piece = (yy >= 140) & (yy < 146) & (xx >= 10) & (xx < 16)
    big_mat = (yy >= 146) & (xx < 60)
    lab2[piece] = 2
    srgb2 = srgb.copy()
    srgb2[big_mat] = linear_to_srgb(LEAF * 0.15)
    sup2 = support.copy()
    sup2[piece | big_mat] = 2
    out2 = look.with_shaded_tips(lab2, srgb2, PPC, support=sup2)
    assert not out2[big_mat].any() and (out2[tip] == 1).mean() > 0.9


def test_leaf_glare_in_support_adds_green_filled_edge_glare():
    """잎 가장자리 반사(포화)가 잎 색으로 채워졌는데 둘레가 흙이라 식물에 안 들면, 잎만 맞춰지고 그 자리는 그대로라 각진
    밝은 조각이 남는다 (TG-7 11/04 12시). 같은 날 잎 자리 안이고 그 식물에 붙었으면 색은 그대로 두고 식물에 넣는다."""
    from chartcal.correct import Model
    from chartcal.pipeline import _leaf_glare_in_support
    n, ppc = 120, 10.0
    yy, xx = np.mgrid[:n, :n]
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    leaf = ((xx - 55) / 40.0) ** 2 + ((yy - 60) / 14.0) ** 2 < 1
    true[leaf] = (0.22, 0.58, 0.09)
    blob = ((xx - 55) ** 2 + (yy - 46) ** 2) < 5 ** 2                       # 잎 위쪽 가장자리에 걸친 반사
    true[blob] = (0.7, 1.3, 0.4)                                          # 초록만 포화
    obs, clip3 = np.minimum(true, 1.0).astype(np.float32), true >= 0.98
    clip = clip3.any(-1)
    out = linear_to_srgb(obs).astype(np.float32)                          # 포화는 잎 색(초록)으로 채워진 상태
    labels = (leaf & ~clip).astype(np.int32)
    support = (leaf | blob).astype(np.int32)
    model = Model("linear", np.eye(3))
    cor2, lab2 = _leaf_glare_in_support(out, labels, support, clip, np.zeros(clip.shape, bool),
                                        (obs, clip3, {"wb": np.ones(3)}, model), ppc)
    assert (lab2[blob & clip] == 1).all() and np.allclose(cor2, out)


def test_look_matches_texture_strength():
    """직사광에서는 잎 표면의 작은 굴곡·세포 그늘이 도드라져 잔결이 세다. 잔결 세기(무늬 진폭)를 기준 식물만큼으로
    줄이고(무늬 모양은 그대로), 기준보다 약한 잔결은 키우지 않는다."""
    n = 160
    yy, xx = np.mgrid[:n, :n]
    ref_img, leaf = _plant()
    pat = np.sin(xx / 2.5) * np.cos(yy / 3.5)
    strong = ref_img.copy()
    strong[leaf] = (LEAF * (1 + 0.16 * pat)[..., None])[leaf]             # 잔결 두 배
    weak = ref_img.copy()
    weak[leaf] = (LEAF * (1 + 0.03 * pat)[..., None])[leaf]               # 잔결 약함
    ref, fs, fw = _frame(ref_img, 5, 10), _frame(strong, 5, 14), _frame(weak, 5, 16)
    look.assign_targets([ref, fs, fw], lambda f: f.time.hour == 10)
    m = _inner(leaf)
    lab = lambda o: linear_srgb_to_lab_d50(o.reshape(-1, 3).astype(np.float64)).reshape(o.shape)[..., 0]
    amp = lambda o: np.corrcoef(lab(o)[m], pat[m])[0, 1] * lab(o)[m].std()   # 무늬 방향 진폭
    a_ref, a_s, a_w = amp(ref_img), amp(look.apply(fs.img, fs.labels, fs.plants, PPC)), amp(look.apply(fw.img, fw.labels, fw.plants, PPC))
    assert amp(strong) > 1.7 * a_ref
    assert abs(a_s / a_ref - 1) < 0.2                                     # 기준 세기로
    assert abs(a_w / amp(weak) - 1) < 0.1                                 # 약한 잔결은 그대로


def test_look_keeps_day_to_day_change():
    """날짜마다 그날 기준에 맞추므로 날이 바뀌며 생긴 색 변화(붉어짐)는 남는다."""
    red = LEAF * np.array([1.4, 1.0, 1.0])
    fr = [_frame(_plant()[0], 5, 10), _frame(_plant(0.6, 0.04)[0], 5, 12),
          _frame(_plant(color=red)[0], 6, 10), _frame(_plant(0.6, 0.04, color=red)[0], 6, 12)]
    look.assign_targets(fr, lambda f: f.time.hour == 10)
    leaf = _inner(_plant()[1])
    a = [_lab(look.apply(f.img, f.labels, f.plants, PPC), leaf)[:, 1].mean() for f in fr]
    ref_change = _lab(fr[2].img, leaf)[:, 1].mean() - _lab(fr[0].img, leaf)[:, 1].mean()
    assert ref_change > 5
    assert abs((a[3] - a[1]) - ref_change) < 1.5                          # 12시 사진끼리도 같은 만큼 바뀜
    assert abs(a[1] - a[0]) < 1.5 and abs(a[3] - a[2]) < 1.5              # 같은 날 안에서는 같음


def test_look_without_reference_only_evens_light():
    """그날 기준 사진이 없으면 평균 색은 그대로 두고 큰 명암의 퍼짐(SELF_L_STD)과 중간 무늬(MF_SELF)만 줄인다."""
    img, leaf = _plant(sun=0.6, sheen=0.04)
    f = _frame(img, 5, 12)
    look.assign_targets([f], lambda f: False)
    assert f.plants[0]["look_refs"] == 0 and "기준 사진 없음" in f.props["look"]
    out = look.apply(f.img, f.labels, f.plants, PPC)
    m = _inner(leaf)
    mu, cov = f.plants[0]["look"][:2]
    assert np.linalg.norm(_lab(out, m).mean(0) - _lab(img, m).mean(0)) < 1.5
    assert np.sqrt(cov[0, 0]) > look.SELF_L_STD + 1                       # 맞추기 전 큰 명암 퍼짐이 컸음
    lab = linear_srgb_to_lab_d50(out.reshape(-1, 3).astype(np.float64)).reshape(out.shape)
    _, cov2 = look._robust(look.coarse(lab, m, look.VLF_CM * PPC)[m].astype(np.float64))
    assert np.sqrt(cov2[0, 0]) < look.SELF_L_STD + 0.5
    xx = np.mgrid[:160, :160][1]
    step = lambda lab: lab[m & (xx >= 82)][:, 0].mean() - lab[m & (xx < 78)][:, 0].mean()
    before = linear_srgb_to_lab_d50(img.reshape(-1, 3).astype(np.float64)).reshape(img.shape)
    assert step(lab) < 0.7 * step(before)                                 # 해 든 쪽 경계도 줄어듦


def test_look_reference_needs_no_flags():
    """기준이 될 수 있는 사진: 자기 차트로 보정했고 차트 조명·차트 안 그늘 경고가 없음."""
    from chartcal.pipeline import look_reference
    f = SimpleNamespace(model=object(), status="ok", flags=[], props={}, plants=[])
    assert look_reference(f)
    assert not look_reference(SimpleNamespace(**{**vars(f), "flags": ["차트 조명 불일치 ×1.36 (반사·직사광 의심)"]}))
    assert not look_reference(SimpleNamespace(**{**vars(f), "props": {"chart_shade": 0.46}}))
    assert not look_reference(SimpleNamespace(**{**vars(f), "status": "neighbor"}))


def test_look_reference_plant_must_have_little_glare():
    """기준 사진이라도 그 식물이 많이 포화(반사)됐으면 그 식물의 기준으로 쓰지 않는다 (식물마다 고름)."""
    ref, sun = _frame(_plant()[0], 5, 10), _frame(_plant(0.6, 0.04)[0], 5, 12)
    ref.plants[0]["glare_frac"] = 0.4
    look.assign_targets([ref, sun], lambda f: f.time.hour == 10)
    assert sun.plants[0]["look_refs"] == 0 and "기준 사진 없음" in sun.props["look"]


def test_glint_fill_matches_neighbouring_leaf():
    """잎 위 작은 반짝임(세 채널 포화)과 번져 밝은 테두리: 바로 옆 잎 색으로 채워 연한 점이 남지 않는다."""
    from chartcal.correct import Model
    from chartcal.pipeline import correct_raw
    n = 120
    leaf_c = np.array([0.15, 0.39, 0.06], np.float32)                  # 카메라 = 보정 선형 (단위 행렬 모델)
    true = np.broadcast_to(np.array([0.10, 0.07, 0.05], np.float32), (n, n, 3)).copy()
    true[20:100, 20:100] = leaf_c
    glints = [(40, 40), (40, 70), (60, 55), (80, 40), (80, 75)]
    ring = np.zeros((n, n), bool)
    for y, x in glints:
        ring[y - 2:y + 4, x - 2:x + 4] = True
        true[y - 2:y + 4, x - 2:x + 4] = leaf_c + 0.25                   # 번져 밝은 테두리 (포화 안 됨)
        true[y:y + 2, x:x + 2] = 1.5                                      # 반짝임 (세 채널 포화)
    obs, clip3 = np.minimum(true, 1.0), true >= 0.98
    out, ref_lin, clip, rec = correct_raw(obs, clip3, {"wb": np.ones(3)}, Model("linear", np.eye(3)), ppc=PPC)
    spot = ring & ~clip3.any(-1)
    core = clip3.all(-1)
    assert core.sum() == 4 * len(glints)
    for m in (core, spot):                                               # 반짝임·테두리 모두 잎 색 (±10%)
        assert np.abs(ref_lin[m] / leaf_c - 1).max() < 0.10
    assert clip[core].all()                                              # 지표에서는 여전히 '색을 모름'


def test_defringe_purple_ring_near_highlight():
    """밝은 알갱이 둘레의 보라 번짐은 같은 밝기의 무채색으로, 잎(초록)·멀리 있는 보라 물체는 그대로."""
    from chartcal.recover import LUM, defringe
    n = 80
    cor = np.full((n, n, 3), 0.05, np.float32)
    yy, xx = np.mgrid[:n, :n]
    clip3 = np.zeros((n, n, 3), bool)
    d1, d2 = np.hypot(yy - 20, xx - 20), np.hypot(yy - 20, xx - 60)
    clip3[d1 < 4] = clip3[d2 < 4] = True
    fringe = (d1 >= 4) & (d1 < 5)                                        # 반짝임에서 1–2 px (FRINGE_CM × PPC = 2 px 안)
    cor[fringe] = (0.50, 0.30, 0.55)                                     # 보라 번짐
    green = (d2 >= 4) & (d2 < 5)
    cor[green] = (0.20, 0.45, 0.08)                                      # 반짝임 옆 잎
    far = (yy > 60) & (xx > 60)
    cor[far] = (0.50, 0.30, 0.55)                                        # 반짝임과 먼 보라 물체
    m, vals = defringe(cor, np.where(clip3, 1.0, cor), clip3, ppc=PPC)
    new = cor.copy()
    new[m] = vals
    assert m[fringe].all() and not m[green].any() and not m[far].any()
    assert np.abs(new[fringe] - new[fringe].mean(-1, keepdims=True)).max() < 1e-4      # 무채색
    assert np.allclose(new[fringe] @ LUM, cor[fringe] @ LUM, atol=1e-4)                # 밝기는 그대로


def test_look_uses_nearest_day_when_none_that_day():
    """그날 사진이 해 든 사진 한 장뿐이면(TG-7 11/02 16시) 24시간 안 가장 가까운 다른 날 기준 사진에 맞춘다.
    더 멀면 기준 없이 식물 안 밝기 퍼짐만 줄인다."""
    from datetime import timedelta
    ref = _frame(_plant()[0], 6, 8)                                       # 다음 날 8시, 흐린 빛
    sun = _frame(_plant(0.6, 0.04)[0], 5, 16)                             # 전날 16시, 해 든 사진 한 장
    sun.plants[0]["glare_frac"] = 0.4
    look.assign_targets([sun, ref], lambda f: True)
    p = sun.plants[0]
    assert p["look_refs"] == 1 and p["look_hours"] == pytest.approx(16)
    assert "가까운 날 1개 (최대 16시간 차)" in sun.props["look"]
    far = _frame(_plant(0.6, 0.04)[0], 5, 16)
    far.plants[0]["glare_frac"] = 0.4
    ref2 = _frame(_plant()[0], 6, 8)
    ref2.time = far.time + timedelta(hours=30)
    look.assign_targets([far, ref2], lambda f: True)
    assert far.plants[0]["look_refs"] == 0 and "기준 사진 없음" in far.props["look"]


def test_look_keeps_perlite_and_soil_inside_plant_label():
    """식물 라벨에는 잎에 닿은 펄라이트(포화를 무채색으로 채움)와 흙 틈도 들어 있다. 이것까지 잎 색에 맞추면 흰 돌·갈색 흙이
    연두색이 되어 잎 둘레에 경계선 같은 얼룩이 생긴다 (TG-7 11/03–04). 잎만 맞추고 펄라이트·흙은 그대로 둔다."""
    import cv2
    ref_img, leaf = _plant()
    img, _ = _plant(sun=0.6, sheen=0.04)
    yy, xx = np.mgrid[:160, :160]
    perl = (((xx - 80) ** 2 + (yy - 119) ** 2) < 5 ** 2) & ~leaf               # 잎 아래 가장자리에 닿은 흰 돌
    img[perl] = (0.8, 0.8, 0.8)
    ref, f = _frame(ref_img, 5, 10), _frame(img, 5, 12)
    look.assign_targets([ref, f], lambda f: f.time.hour == 10)
    lab_id = f.plants[0]["label"]
    labels = f.labels.copy()
    labels[perl] = lab_id                                                 # 잎에 붙은 반사로 식물에 들어감
    gap = ~leaf & (cv2.dilate(leaf.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~perl
    labels[gap] = lab_id                                                  # 닫힘 연산으로 들어간 잎 둘레 흙
    out = look.apply(f.img, labels, f.plants, PPC)
    exg = lambda x: (2 * x[:, 1] - x[:, 0] - x[:, 2]) / x.sum(-1)
    srgb = lambda x: linear_to_srgb(np.clip(x, 0, 1))
    assert exg(srgb(out[perl])).max() < 0.03                              # 펄라이트는 초록이 되지 않음
    assert np.abs(_lab(out, perl)[:, 0] - _lab(img, perl)[:, 0]).mean() < 2
    assert np.abs(out[gap] - img[gap]).max() < 1e-6                       # 갈색 흙 틈은 그대로
    m = _inner(leaf)
    assert _lab(img, m)[:, 0].mean() - _lab(out, m)[:, 0].mean() > 2      # 잎은 맞춰짐 (해 든 쪽이 어두워짐)


def test_main_body_drops_small_detached_pieces():
    """식물로 묶인 떨어진 작은 조각(흙 위 이끼·초록빛 흙)은 색 맞춤에서 뺀다. 식물 몸과 큰 조각(잎)은 남긴다."""
    labels = np.zeros((200, 200), np.int32)
    yy, xx = np.mgrid[:200, :200]
    body = ((xx - 80) / 60.0) ** 2 + ((yy - 80) / 35.0) ** 2 < 1
    moss = (np.abs(yy - 150) < 3) & (np.abs(xx - 30) < 3)                 # 0.09 cm² (PPC 20)
    leaf = (yy >= 160) & (yy < 190) & (xx >= 120) & (xx < 150)            # 2.25 cm²: 떨어져 보이는 잎
    labels[body | moss | leaf] = 3
    out = look.main_body(labels, PPC)
    assert (out[body] == 3).all() and (out[leaf] == 3).all() and not out[moss].any()
