"""식물 나누기·따라가기(track.py)를 가상 사진으로 검증: 자라서 닿아도 번호·면적이 이어지는지."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np

from chartcal import look
from chartcal.plant import plant_metrics
from chartcal.track import Tracker, load_snapshot

PPC = 20.0
SOIL = (0.36, 0.29, 0.22)
LEAF = (0.42, 0.55, 0.15)        # 선형 색상각 ≈ 88° (잎)
MAT = (0.10, 0.45, 0.35)         # ≈ 154° (바닥 매트·이끼)
T0 = datetime(2026, 11, 10, 8)
H2 = timedelta(hours=2)


def _mask(shapes, size=(240, 360)):
    m = np.zeros(size, np.uint8)
    for kind, _, *a in shapes:
        if kind == "circle":
            cv2.circle(m, a[0], a[1], 1, -1)
        elif kind == "rect":
            cv2.rectangle(m, a[0], a[1], 1, -1)
        else:
            cv2.ellipse(m, a[0], a[1], 0, 0, 360, 1, -1)
    return m.astype(bool)


def _scene(shapes, shift=(0, 0), size=(240, 360)):
    """무늬 있는 흙 위에 도형 [(종류, 색, 인자…)] (뒤의 것이 위). shift = 카메라 이동 (x, y px)."""
    rng = np.random.default_rng(0)
    spots = cv2.GaussianBlur(rng.random(size).astype(np.float32), (0, 0), 3)
    img = np.empty((*size, 3), np.float32)
    img[:] = SOIL
    img *= (0.8 + 0.4 * (spots - spots.min()) / (np.ptp(spots) + 1e-6))[..., None]
    for sh in shapes:
        img[_mask([sh], size)] = sh[1]
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(img, M, size[::-1], borderMode=cv2.BORDER_REFLECT)


def _run(frames):
    tr = Tracker()
    out = []
    for img, t in frames:
        plants = plant_metrics(img, PPC, tracker=tr, time=t)[0]
        out.append({p["id"]: p for p in plants})
    return out, tr


def _cm2(m):
    return m.sum() / PPC ** 2


def test_touching_plants_keep_their_own_area_and_number():
    """두 포기가 자라 맞닿아도 한 덩어리로 합치지 않고 번호·면적을 따로 낸다 (예전엔 한 개체 2배 면적)."""
    a = [("circle", LEAF, (120, 120), 25), ("circle", LEAF, (190, 120), 25)]
    b = [("circle", LEAF, (120, 120), 38), ("circle", LEAF, (190, 120), 38)]
    assert len(plant_metrics(_scene(b), PPC)[0]) == 1                     # 예전 방식: 한 덩어리
    res, _ = _run([(_scene(a), T0), (_scene(b), T0 + H2)])
    assert set(res[0]) == set(res[1]) == {"P1", "P2"}
    half = _cm2(_mask(b)) / 2
    for pid in ("P1", "P2"):
        assert abs(res[1][pid]["area_cm2"] - half) / half < 0.05
    assert res[1]["P1"]["cx"] < res[1]["P2"]["cx"]


def test_mat_touching_plant_is_not_absorbed():
    """잎이 바닥 매트 위로 뻗어 픽셀로 이어져도 매트(색상각 150° 대)는 따로 — 식물 면적은 잎만.
    매트는 첫 사진 식물과 색이 달라 표에 넣지 않는다."""
    a = [("circle", LEAF, (120, 120), 30)]
    b = [("rect", MAT, (140, 50), (330, 200)), ("circle", LEAF, (120, 120), 33)]
    tr = Tracker()
    plant_metrics(_scene(a), PPC, tracker=tr, time=T0)
    plants, _, lab = plant_metrics(_scene(b), PPC, tracker=tr, time=T0 + H2, labels=True)
    leaf = _cm2(_mask([b[1]]))
    assert [p["id"] for p in plants] == ["P1"]
    assert abs(plants[0]["area_cm2"] - leaf) / leaf < 0.03
    assert not lab[60:190, 200:320].any()                                 # 돌려주는 라벨(식물)에 매트는 없음
    mat = tr.last[60:190, 200:320]                                        # 안에서는 식물이 아닌 다른 개체 하나로 기억
    assert len(np.unique(mat)) == 1 and mat[0, 0] not in (0, plants[0]["label"])


def test_leaf_tip_over_mat_stays_with_plant():
    """매트가 이미 따로 잡혀 있어도, 그 위로 뻗은 잎 끝은 가까운 매트가 아니라 식물이 갖는다 (색이 맞는 쪽으로만 넓힘)."""
    plant, mat = ("circle", LEAF, (110, 120), 25), ("rect", MAT, (160, 60), (330, 190))
    tip = ("ellipse", LEAF, (165, 120), (40, 7))                          # 매트 안으로 2 cm 넘게 들어감
    tr = Tracker()
    plant_metrics(_scene([mat, plant]), PPC, tracker=tr, time=T0)
    plants = plant_metrics(_scene([mat, plant, tip]), PPC, tracker=tr, time=T0 + H2)[0]
    leaf = min(plants, key=lambda p: p["hue"])
    true = _cm2(_mask([plant, tip]))
    assert abs(leaf["area_cm2"] - true) / true < 0.03


def test_colour_noise_in_new_growth_is_not_cut():
    """새로 자란 자리에 색이 튀는 낱 픽셀(4%)이 섞여도 잘라 내지 않는다 (덩어리진 것만 다른 것으로 봄)."""
    a = [("circle", LEAF, (150, 120), 25)]
    b = [("circle", LEAF, (150, 120), 40)]
    img = _scene(b)
    rng = np.random.default_rng(1)
    noisy = _mask(b) & (rng.random(img.shape[:2]) < 0.04)
    img[noisy] = MAT
    res, _ = _run([(_scene(a), T0), (img, T0 + H2)])
    assert set(res[1]) == {"P1"}
    assert abs(res[1]["P1"]["area_cm2"] - _cm2(_mask(b))) / _cm2(_mask(b)) < 0.02


def test_neighbour_appearing_through_thin_link_is_separate():
    """앞 사진에 없던 옆 식물 잎(식물의 40%)이 0.2 cm 폭 줄기로만 이어져 나타나면 다른 개체 — 면적이 튀지 않는다."""
    a = [("circle", LEAF, (120, 120), 30)]
    b = a + [("rect", LEAF, (148, 118), (200, 121)), ("circle", LEAF, (215, 120), 19)]
    res, _ = _run([(_scene(a), T0), (_scene(b), T0 + H2), (_scene(b), T0 + 2 * H2)])
    plant = _cm2(_mask(a))
    assert set(res[1]) == {"P1"} and set(res[2]) == {"P1", "P2*"}          # 새 개체는 두 번째로 보인 사진부터 표에
    for r in res[1:]:
        assert abs(r["P1"]["area_cm2"] - plant) / plant < 0.06


def test_new_background_pieces_merge_and_stay_out_of_the_table():
    """첫 사진에 없던 매트 조각들: 맞닿으면 하나로 합치고, 사진 가장자리에 닿거나 식물과 색이 다르면 표에 안 넣는다.
    안쪽에 새로 난 식물 색 덩어리(1 cm² 이상)는 두 번째로 보인 사진부터 별표 번호로 넣는다."""
    plant = ("circle", LEAF, (120, 100), 25)
    mats = [("rect", MAT, (0, 200), (150, 239)), ("rect", MAT, (170, 200), (359, 239))]
    joined = ("rect", MAT, (0, 200), (359, 239))
    seedling = ("circle", LEAF, (280, 90), 14)
    inner_mat = ("rect", MAT, (230, 130), (300, 170))                     # 안쪽에 있어도 색이 다르면 안 넣음
    tr = Tracker()
    plant_metrics(_scene([plant]), PPC, tracker=tr, time=T0)
    p2 = plant_metrics(_scene([plant] + mats), PPC, tracker=tr, time=T0 + H2)[0]
    scene = _scene([plant, joined, seedling, inner_mat])
    p3 = plant_metrics(scene, PPC, tracker=tr, time=T0 + 2 * H2)[0]
    p4 = plant_metrics(scene, PPC, tracker=tr, time=T0 + 3 * H2)[0]
    assert [p["id"] for p in p2] == [p["id"] for p in p3] == ["P1"]
    assert sorted(p["id"] for p in p4) == ["P1", "P2*"]
    assert len(np.unique(tr.last[205:235, 5:355])) == 1                    # 매트 = 개체 하나


def test_leaf_growing_out_of_pot_is_kept():
    """화분 밖으로 2.8 cm 뻗은 잎(밤사이)도 그 식물 — 자르지 않는다."""
    a = [("circle", LEAF, (120, 120), 25)]
    b = [("circle", LEAF, (120, 120), 26), ("ellipse", LEAF, (170, 120), (32, 8))]
    res, _ = _run([(_scene(a), T0), (_scene(b), T0 + timedelta(hours=16))])
    assert set(res[1]) == {"P1"}
    true = _cm2(_mask(b))
    assert abs(res[1]["P1"]["area_cm2"] - true) / true < 0.02


def test_camera_shift_is_followed():
    """카메라가 2 cm 움직이고 두 포기가 맞닿아도 자리를 옮겨 따라간다."""
    a = [("circle", LEAF, (110, 120), 25), ("circle", LEAF, (180, 120), 25)]
    b = [("circle", LEAF, (110, 120), 37), ("circle", LEAF, (180, 120), 37)]
    res, tr = _run([(_scene(a), T0), (_scene(b, shift=(40, 10)), T0 + H2)])
    assert abs(tr.off[0] - 40) < 3 and abs(tr.off[1] - 10) < 3
    assert set(res[1]) == {"P1", "P2"} and res[1]["P1"]["cx"] < res[1]["P2"]["cx"]
    half = _cm2(_mask(b)) / 2
    for pid in ("P1", "P2"):
        assert abs(res[1][pid]["area_cm2"] - half) / half < 0.05


def test_leaf_reaching_known_neighbour_stays_with_its_plant():
    """잎이 2시간마다 조금씩 자라 옆 모종에 닿아도 모종은 따로, 잎은 거의 다 원래 식물에."""
    base = [("circle", LEAF, (110, 120), 25), ("circle", LEAF, (205, 120), 12)]
    leaf = lambda x1: ("ellipse", LEAF, ((135 + x1) // 2, 120), ((x1 - 125) // 2, 6))
    frames = [(_scene(base), T0)] + [(_scene(base + [leaf(x1)]), T0 + H2 * (i + 1))
                                     for i, x1 in enumerate((160, 178, 196))]
    res, _ = _run(frames)
    assert all(set(r) == {"P1", "P2"} for r in res)
    seedling = _cm2(_mask([base[1]]))
    assert abs(res[-1]["P2"]["area_cm2"] - seedling) / seedling < 0.25
    plant = _cm2(_mask([base[0], leaf(196)]) & ~_mask([base[1]]))
    assert abs(res[-1]["P1"]["area_cm2"] - plant) / plant < 0.04


def test_first_frame_groups_detached_leaf_but_not_mat():
    """첫 사진: 그늘에 끊겨 0.25 cm 떨어진 같은 색 잎 끝은 같은 식물, 0.35 cm 떨어진 매트(색이 다름)는 따로."""
    sh = [("circle", LEAF, (120, 100), 25), ("ellipse", LEAF, (161, 100), (10, 5)), ("rect", MAT, (60, 132), (180, 190))]
    res, _ = _run([(_scene(sh), T0)])
    assert len(res[0]) == 2
    plant = min(res[0].values(), key=lambda p: p["hue"])
    assert abs(plant["area_cm2"] - _cm2(_mask(sh[:2]))) / _cm2(_mask(sh[:2])) < 0.02


def test_saved_image_uses_the_same_split():
    """저장 그림(2배 해상도)은 분석 때 나눈 자리를 그대로 써서 같은 이름·면적."""
    a = [("circle", LEAF, (120, 120), 25), ("circle", LEAF, (190, 120), 25)]
    b = [("circle", LEAF, (120, 120), 38), ("circle", LEAF, (190, 120), 38)]
    tr = Tracker()
    plant_metrics(_scene(a), PPC, tracker=tr, time=T0)
    ana = {p["id"]: p for p in plant_metrics(_scene(b), PPC, tracker=tr, time=T0 + H2)[0]}
    big = cv2.resize(_scene(b), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    out = {p["id"]: p for p in plant_metrics(big, 2 * PPC, prior=load_snapshot(tr.snapshot()))[0]}
    assert set(out) == set(ana) == {"P1", "P2"}
    for pid in out:
        assert abs(out[pid]["area_cm2"] - ana[pid]["area_cm2"]) / ana[pid]["area_cm2"] < 0.03


def test_match_plants_by_id_ignores_position():
    ref = [{"id": "P1", "cx": 0.2, "cy": 0.5, "look_target": "A"}, {"id": "P2", "cx": 0.8, "cy": 0.5, "look_target": "B"}]
    plants = [{"id": "P2", "cx": 0.25, "cy": 0.5}, {"id": None, "cx": 0.8, "cy": 0.5}]
    look.match_plants(plants, ref, by_id=True)
    assert plants[0]["look_target"] == "B" and "look_target" not in plants[1]


def test_reference_found_by_number_after_camera_moved():
    """같은 번호면 카메라가 움직여 중심이 0.08 옮겨 가도 같은 날 기준 사진의 그 식물을 쓴다."""
    lk = (np.zeros(3), np.eye(3), 1.0, None)
    ref = SimpleNamespace(time=datetime(2026, 11, 5, 10), props={},
                          plants=[{"id": "P1", "cx": 0.30, "cy": 0.5, "glare_frac": 0.0, "look": lk}])
    cur = SimpleNamespace(time=datetime(2026, 11, 5, 12), props={},
                          plants=[{"id": "P1", "cx": 0.38, "cy": 0.5, "glare_frac": 0.4, "look": lk}])
    look.assign_targets([ref, cur], lambda f: f.time.hour == 10)
    assert cur.plants[0]["look_refs"] == 1 and cur.plants[0]["look_hours"] == 0


def test_leaf_hidden_for_one_frame_returns_to_its_plant():
    """한낮 반사로 잎 하나(식물의 30%)가 한 장에서 안 보이다가 돌아와도 그 식물이다 — 잎자루가 가늘어도(0.2 cm)
    새로 닿은 옆 식물로 보지 않는다. 최근 하루 동안 차지했던 자리를 기억하기 때문."""
    body = ("circle", LEAF, (120, 120), 30)
    leaf = [("rect", LEAF, (148, 118), (175, 121)), ("ellipse", LEAF, (200, 120), (27, 10))]
    full, hidden = _scene([body] + leaf), _scene([body])
    res, _ = _run([(full, T0), (hidden, T0 + H2), (full, T0 + 2 * H2), (full, T0 + 3 * H2)])
    true = _cm2(_mask([body] + leaf))
    assert all(set(r) == {"P1"} for r in res)
    for r in (res[0], res[2], res[3]):
        assert abs(r["P1"]["area_cm2"] - true) / true < 0.02


def test_speck_touched_by_growing_leaf_does_not_take_the_leaf():
    """식물 옆에 따로 잡혀 있던 작은 초록 점(0.4 cm²) 위로 잎이 자라도 점이 잎을 나눠 갖지 않는다 — 잎은 전부 그 식물."""
    plant, speck = ("circle", LEAF, (110, 120), 25), ("circle", LEAF, (170, 120), 7)
    leaf = ("ellipse", LEAF, (160, 120), (45, 12))                        # 점을 덮으며 자란 잎
    res, _ = _run([(_scene([plant, speck]), T0), (_scene([plant, speck, leaf]), T0 + H2)])
    assert set(res[0]) == {"P1", "P2"} and set(res[1]) == {"P1"}
    true = _cm2(_mask([plant, speck, leaf]))
    assert abs(res[1]["P1"]["area_cm2"] - true) / true < 0.02


def test_glare_patch_takes_surrounding_leaf_colour():
    """잎 위 흰 반사(색 모름)는 둘레 잎 색으로 본다 — 가장자리에 흙 색 픽셀 하나가 붙어 있어도 반사 자리가 통째로
    '색이 다른 덩어리'가 되어 잘려 나가지 않는다."""
    from chartcal.color import srgb_to_linear
    from chartcal.track import pixel_hue
    img = _scene([("circle", LEAF, (150, 120), 40)])
    img[100:140, 150:190] = 0.97                                          # 흰 반사 (무채색)
    img[120, 189] = (0.60, 0.20, 0.10)                                    # 반사 가장자리의 붉은 흙 픽셀 하나
    mask = _mask([("circle", LEAF, (150, 120), 40)])
    hue = pixel_hue(srgb_to_linear(img), mask, None, PPC)
    leaf_hue = np.nanmedian(hue[mask & (img[..., 1] < 0.9)])
    assert np.abs(hue[105:135, 155:185] - leaf_hue).max() < 10


def _cross(c, arm=30, w=7):
    """십자 모양 식물 (잎 넷)."""
    x, y = c
    return [("ellipse", LEAF, (x + dx, y + dy), ax) for dx, dy, ax in
            ((arm // 2, 0, (arm // 2 + 2, w)), (-arm // 2, 0, (arm // 2 + 2, w)),
             (0, arm // 2, (w, arm // 2 + 2)), (0, -arm // 2, (w, arm // 2 + 2)))]


def test_soil_specks_between_leaves_are_dropped():
    """잎 사이 흙 위의 초록 점(0.8 cm 안)은 식물에 붙이지 않는다 — 식물 중심에서 점까지 선이 흙 위를 지나기 때문.
    잎 끝 바로 너머(선이 잎 위로 감)에 0.25 cm 떨어진 잎 조각은 그 식물."""
    plant = _cross((150, 120))
    specks = [("circle", LEAF, (150 + dx, 120 + dy), 2) for dx, dy in ((22, 22), (-24, 20), (20, -25), (-22, -22))]
    tip = ("ellipse", LEAF, (150 + 32 + 5 + 8, 120), (8, 4))              # 오른쪽 잎 끝(x=182)에서 5 px(0.25 cm)
    scene = _scene(plant + specks + [tip])
    res, _ = _run([(scene, T0), (scene, T0 + H2)])
    true = _cm2(_mask(plant + [tip]))
    for r in res:
        assert set(r) == {"P1"}
        assert abs(r["P1"]["area_cm2"] - true) / true < 0.03


TRAY = (0.15, 0.15, 0.15)


def _tray_scene(extra=(), shift=(0, 0)):
    """검은 트레이(매끈한 회색) 위 흙 화분 둘(반지름 4.5 cm, PPC 10), 트레이 밖은 무늬 있는 흙(모종판)."""
    size = (300, 420)
    img = _scene([], size=size)
    img[40:260, 30:290] = TRAY
    for x in (95, 225):
        m = _mask([("circle", None, (x, 150), 45)], size)
        img[m] = _scene([], size=size)[m]
    for sh in extra:
        img[_mask([sh], size)] = sh[1]
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    return cv2.warpAffine(img, M, size[::-1], borderMode=cv2.BORDER_REFLECT)


def test_only_plants_in_pots_get_numbers():
    """화분 안 식물만 번호 (화분 순서 P1, P2): 트레이 밖 모종, 화분 속 작은 이끼 덩어리는 표에서 뺀다.
    화분 밖으로 뻗은 잎은 자르지 않는다. 카메라가 움직여도 같은 화분으로 센다."""
    from chartcal.pipeline import keep_potted
    from chartcal.track import Tracker
    left = [("circle", LEAF, (95, 150), 14), ("ellipse", LEAF, (125, 150), (35, 5))]   # 잎이 화분 테두리 밖으로 2 cm
    right = [("circle", LEAF, (225, 150), 16)]
    outside = [("circle", LEAF, (370, 230), 15)]
    moss = [("circle", LEAF, (232, 115), 6)]                                          # 같은 화분 안 작은 덩어리
    shapes = left + right + outside + moss
    tr = Tracker()
    frames = []
    for i, sh in enumerate(((0, 0), (0, 0), (12, 6))):
        img = _tray_scene(shapes, shift=sh)
        plants = plant_metrics(img, 10.0, tracker=tr, time=T0 + H2 * i)[0]
        frames.append(SimpleNamespace(plants=plants, plant_split=tr.snapshot(), pots=None))
    assert len(frames[0].plants) == 4                                               # 화분을 고르기 전에는 넷 다
    names, pots = tr.pot_names()
    assert len(pots) == 2 and all(abs(r / 10.0 - 4.5) < 0.5 for _, _, r in pots)
    assert keep_potted(frames, tr) == 2
    for f in frames:
        got = {p["id"]: p for p in f.plants}
        assert set(got) == {"P1", "P2"} and got["P1"]["cx"] < got["P2"]["cx"]
        assert set(f.plant_split[1].values()) == {"P1", "P2"}
    true = _mask(left, (300, 420)).sum() / 100.0
    assert abs(frames[0].plants[0]["area_cm2"] - true) / true < 0.03


def test_no_pots_found_keeps_every_plant():
    """화분(트레이)이 안 보이는 사진이면 예전처럼 모든 식물을 표에 둔다."""
    from chartcal.pipeline import keep_potted
    a = [("circle", LEAF, (120, 120), 25), ("circle", LEAF, (220, 120), 25)]
    res, tr = _run([(_scene(a), T0), (_scene(a), T0 + H2)])
    assert tr.pot_names() == (None, [])
    f = SimpleNamespace(plants=list(res[1].values()), plant_split=tr.snapshot(), pots=None)
    assert keep_potted([f], tr) == 0 and {p["id"] for p in f.plants} == {"P1", "P2"}


def test_leaf_lying_over_the_chart_card_is_kept():
    """차트 패드 위로 덮인 잎은 식물 면적에 넣고(예전엔 패드 둘레를 통째로 빼서 반듯하게 잘림), 색칸 창 안 초록과
    패드 안에만 있는 초록 점은 넣지 않는다."""
    quad = np.array([[200, 100], [240, 100], [240, 130], [200, 130]], float)     # 색칸 창 (2 × 1.5 cm)
    plant = [("circle", LEAF, (120, 115), 25), ("ellipse", LEAF, (165, 115), (35, 6))]  # 잎 끝이 패드 위로
    img = _scene(plant + [("rect", (0.6, 0.6, 0.6), (175, 76), (265, 154))] + plant[1:]
                 + [("rect", LEAF, (205, 105), (235, 125)), ("circle", LEAF, (250, 145), 3)])
    p = plant_metrics(img, PPC, quad)[0]
    assert len(p) == 1
    true = _cm2(_mask(plant))
    assert abs(p[0]["area_cm2"] - true) / true < 0.03


def test_background_hanging_on_a_leaf_outside_the_pot_is_dropped():
    """화분 밖에서 잎 끝에 가는 이음(0.3 cm 폭 3 px, PPC 10)으로 줄줄이 붙은 덩어리(철망 칸 사이로 비친 바닥)는 그 식물이
    아니다. 화분 밖으로 뻗은 넓은 잎(폭 1 cm)은 그대로 둔다."""
    from chartcal.track import Tracker
    plant = [("circle", LEAF, (95, 150), 20), ("ellipse", LEAF, (125, 150), (35, 5)),   # 화분 밖 2 cm 잎
             ("ellipse", LEAF, (95, 175), (5, 17))]                                     # 아래로 뻗은 잎 (끝 y=192)
    link = [("rect", LEAF, (94, 188), (96, 206 + 3 * 12))]
    chain = [("rect", LEAF, (90, 206 + i * 12), (100, 206 + i * 12 + 8)) for i in range(3)]   # 화분(테두리 y=195) 밖, 잎 끝에서 1.4 cm
    shapes = plant + link + chain
    tr = Tracker()
    for i in range(4):
        plant_metrics(_tray_scene(shapes), 10.0, tracker=tr, time=T0 + H2 * i)
    names, pots = tr.pot_names()
    k = next(k for k, v in names.items() if v == "P1")
    got = tr.last == k
    true_plant = _mask(plant, (300, 420))
    hang = _mask(chain, (300, 420)) & ~true_plant
    assert not (got & hang).any()                                                   # 덩어리 줄은 빠짐
    assert (got & true_plant).sum() / true_plant.sum() > 0.97                       # 잎은 그대로


def _absorb_run(blob_color):
    """화분 안: 식물(반지름 2 cm) 옆 0.6 cm에 덩어리가 새로 생기고(3번째 사진), 다음 사진에 넓은 잎으로 식물과 이어짐."""
    from chartcal.track import Tracker
    plant = [("circle", LEAF, (95, 150), 20)]
    blob = [("circle", blob_color, (95, 183), 7)]
    bridge = [("ellipse", LEAF, (95, 172), (6, 6))]
    tr = Tracker()
    scenes = [plant, plant, plant + blob, plant + blob + bridge]
    res = []
    for i, sh in enumerate(scenes):
        res.append({p["id"]: p for p in plant_metrics(_tray_scene(sh), 10.0, tracker=tr, time=T0 + H2 * i)[0]})
    names, _ = tr.pot_names()
    k = next(k for k, v in names.items() if v == "P1")
    return tr, k, plant, blob, bridge


def test_leaf_piece_in_the_same_pot_is_merged_but_moss_is_not():
    """화분 안에서 식물에 닿은, 색이 맞는 따로 된 덩어리(떨어져 나갔던 잎)는 그 식물로 합친다 — 따로 두면 다음 사진부터
    잎을 나눠 가졌다. 색이 다른 덩어리(이끼)는 닿아도 따로 둔다."""
    tr, k, plant, blob, bridge = _absorb_run(LEAF)
    got = tr.last == k
    assert got[_mask(blob, (300, 420))].mean() > 0.95
    tr, k, plant, blob, bridge = _absorb_run(MAT)
    got = tr.last == k
    assert got[_mask(blob, (300, 420)) & ~_mask(bridge, (300, 420))].mean() < 0.05
    assert got[_mask(plant, (300, 420))].mean() > 0.95


def test_plant_shape_metrics():
    """모양 지표: 0.3 cm 파장 잔물결 타원은 매끈한 타원보다 윤곽 프랙털 차원이 크고(2 cm 큰 물결은 거의 그대로),
    십자형은 solidity가 작고, 옆 식물과 맞닿은 울퉁불퉁한 경계는 프랙털 차원에 안 들어감."""
    from chartcal.plant import _other_near, shape_metrics
    ppc = 20.0

    def wavy(amp_cm, wl_cm):
        t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
        x, y = 200 + 90 * np.cos(t), 150 + 50 * np.sin(t)
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        nx, ny = 50 * np.cos(t), 90 * np.sin(t)
        n = np.hypot(nx, ny)
        d = amp_cm * ppc * np.sin(2 * np.pi * s / (wl_cm * ppc))
        m = np.zeros((300, 400), np.uint8)
        cv2.fillPoly(m, [np.c_[x + d * nx / n, y + d * ny / n].round().astype(np.int32)], 1)
        return m.astype(bool)

    sm = lambda m: shape_metrics(m, 1, _other_near(m.astype(np.int32)), ppc)
    sol, smooth = sm(wavy(0, 1))
    assert sol > 0.97 and smooth < 0.97
    assert sm(wavy(0.05, 0.3))[1] > smooth + 0.05
    assert sm(wavy(0.3, 2.0))[1] < smooth + 0.03
    cross = np.zeros((300, 400), np.uint8)
    cv2.ellipse(cross, (200, 150), (90, 15), 0, 0, 360, 1, -1)
    cv2.ellipse(cross, (200, 150), (15, 90), 0, 0, 360, 1, -1)
    assert sm(cross.astype(bool))[0] < 0.6
    lab = np.zeros((300, 400), np.int32)
    cv2.circle(lab, (150, 150), 70, 1, -1)
    cv2.circle(lab, (260, 150), 70, 2, -1)
    jag = np.arange(400)[None, :] < 205 + np.random.default_rng(0).integers(-4, 5, (300, 1))
    both = lab > 0
    lab[both & jag], lab[both & ~jag] = 1, 2
    for k in (1, 2):
        assert shape_metrics(lab == k, k, _other_near(lab), ppc)[1] < smooth + 0.01


def test_daily_table_uses_low_glare_photos_for_lightness():
    """plants_daily.csv: 하루 × 식물 중앙값. 반사로 많이 포화된 사진은 L*에서 빼고 면적·색상각에는 쓴다.
    이웃 보정 사진은 아예 뺀다."""
    from chartcal.report import daily_rows
    def fr(h, L, glare, status="ok", area=10.0):
        p = {"id": "P1", "area_cm2": area, "hue": 85.0, "L": L, "a": -15.0, "b": 28.0, "dgci": 0.5,
             "solidity": 0.7, "edge_wave": 0.03, "glare_frac": glare}
        return SimpleNamespace(name=f"{h}.ORF", time=datetime(2026, 11, 10, h), plants=[p], flags=[], status=status,
                               model_from="x.ORF" if status == "neighbor" else "")
    frames = [fr(8, 40.0, 0.0), fr(10, 42.0, 0.1), fr(12, 60.0, 0.6, area=13.0), fr(14, 99.0, 0.0, "neighbor", 99.0)]
    (d,) = daily_rows(frames)
    assert d["n_photos"] == 3 and d["n_low_glare"] == 2
    assert d["L"] == 41.0 and d["area_cm2"] == 10.0


def test_chroma_and_hue_angle_from_lab():
    """채도 C* = √(a*² + b*²), 색상각 h° = atan2(b*, a*): 초록 잎은 90°(노랑)–180°(초록) 사이 (McGuire 1992)."""
    img = np.zeros((200, 300, 3), np.float32)
    img[:] = SOIL
    cv2.ellipse(img, (150, 100), (60, 30), 0, 0, 360, LEAF, -1)
    p = plant_metrics(img, PPC)[0][0]
    assert abs(p["C"] - np.hypot(p["a"], p["b"])) < 1e-6
    assert 90 < p["h"] < 180
