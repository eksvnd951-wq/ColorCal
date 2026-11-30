"""보정된 이미지에서 식물 면적·색 지표 (베타).

ExG(초록 정도) 임계값으로 식물을 분리하고, 가까운 잎끼리 묶어 한 개체로 센다.
면적은 차트 패드로 구한 px/cm로 cm² 환산 — 차트와 같은 높이의 잎일 때 정확하다.

햇빛 반사(정반사): 잎 표면에서 거울처럼 반사된 햇빛은 빛의 색(보정 후 흰색)을 더한다. 노출이 높으면 센서가 포화돼
하얗게 날아가고, 그 픽셀은 원래 색을 알 수 없다.
  - 면적: 잎에 붙은 반사 덩어리는 잎으로 센다(흙 위 펄라이트는 둘레가 흙이라 빠짐).
  - RAW에서 한두 채널만 포화된 잎 픽셀은 주변 잎 색으로 되살려(recover.py) 면적과 저장 그림에 쓴다.
  - 색: 포화됐던 픽셀(되살린 것 포함)과 그 1픽셀 테두리는 평균에서 뺀다 — 센서가 직접 잰 픽셀만.
    `glare_frac` = 개체 중 포화(반사) 비율, `recon_frac` = 그중 되살린 비율.
  - `hue`: 선형 RGB 색상각(0 빨강 · 60 노랑 · 120 초록). 채널 차이의 비율이라 흰빛을 더해도(반사), 밝기가 바뀌어도(그늘·노출)
    변하지 않는다(이색 반사 모델, Gevers & Smeulders 1999). 포화되지 않은 반사 픽셀도 쓴다.
"""
import cv2
import numpy as np

from .color import srgb_to_lab_d50, srgb_to_linear
from .tips import leaf_tips, tip_summary

GLARE_LEAF_FRAC = 0.25   # 반사 덩어리 둘레 중 잎이 이 비율 이상이고
GLARE_MIN_CM2 = 0.05     # 넓이가 이 이상이면 잎 위 반사로 보고 잎에 넣는다
GLARE_ENCLOSED = 0.6     # 둘레의 이 비율 이상이 잎이면 크기와 상관없이 잎 (잎 안의 작은 반짝임)
JPEG_WHITE = 0.98        # RAW 포화 마스크가 없을 때(JPEG) 세 채널이 모두 이보다 밝으면 날아간 픽셀
MIN_G = 0.2              # 식물로 볼 최소 초록 밝기 (sRGB 0–1). 그늘진 잎 ≈ 0.25, 검은 트레이 ≈ 0.05–0.15
CHART_WINDOW_SCALE = 1.15  # 차트 색칸 창(검출 네 점)을 이만큼 키운 곳은 늘 잎이 아님 (초록 칸)


def exg_mask(rgb01, thr):
    """ExG = (2G − R − B) / (R + G + B). 어두운 픽셀은 잡음이 비율로 커져 초록으로 튀므로(보정한 RAW의 검은 트레이·화분 속)
    초록 채널이 MIN_G(sRGB)보다 밝은 픽셀만 본다."""
    rgb = np.asarray(rgb01, dtype=np.float32)
    s = rgb.sum(-1) + 1e-6
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    return (exg > thr) & (s > 0.15) & (rgb[..., 1] > MIN_G)


def hue_deg(lin):
    """선형 RGB → 색상각(도). 흰빛을 더하거나(반사) 밝기를 바꿔도(그늘) 같은 값."""
    lin = np.asarray(lin, dtype=np.float64)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    return np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360


def glare_on_leaf(leaf, glare, px_per_cm, leaf_frac=GLARE_LEAF_FRAC, enclosed=GLARE_ENCLOSED):
    """반사(포화) 덩어리 중 잎에 붙은 것만. 둘레가 주로 흙인 덩어리(펄라이트, 흰 돌)는 뺀다.
    둘레의 enclosed 이상이 잎이거나, leaf_frac 이상이 잎이고 GLARE_MIN_CM2 이상이면 잎에 붙은 것."""
    n, lab = cv2.connectedComponents(glare.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(glare.shape, bool)
    grown = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8))   # 바로 바깥 픽셀에 이웃 덩어리 번호
    ring = (grown > 0) & (lab == 0)
    ids = grown[ring].astype(np.int64)
    frac = np.bincount(ids, weights=leaf[ring], minlength=n) / np.maximum(np.bincount(ids, minlength=n), 1)
    area = np.bincount(lab.ravel(), minlength=n) / px_per_cm ** 2
    keep = (frac >= enclosed) | ((frac >= leaf_frac) & (area >= GLARE_MIN_CM2))
    keep[0] = False
    return keep[lab]


def chart_region(shape, quad, scale=2.6):
    """차트(패드 포함) 영역: 차트 네 점을 중심에서 2.6배 키운 사각형."""
    m = np.zeros(shape[:2], np.uint8)
    if quad is not None:
        q = np.asarray(quad, float)
        c = q.mean(0)
        cv2.fillPoly(m, [((q - c) * scale + c).astype(np.int32)], 1)
    return m.astype(bool)


def leaf_mask(rgb01, clip, chart_quad=None, thr=0.08):
    """잎 마스크 uint8: 초록(ExG)·포화 아님·차트 밖, 열림 연산으로 잡음 제거.
    차트 색칸 창(CHART_WINDOW_SCALE)은 늘 뺀다(초록 칸). 그 둘레 패드(chart_region)의 초록은 패드 밖 잎과 이어진 것만 둔다 —
    차트 위로 덮인 잎은 살리고, 패드 안에만 있는 초록(칸 번짐 등)은 뺀다. 예전에는 패드 둘레 전체를 빼서 차트 위 잎이
    반듯하게 잘렸다 (TG-7 2차 11/22 가운데 포기)."""
    leaf = exg_mask(rgb01, thr) & ~clip & ~chart_region(clip.shape, chart_quad, CHART_WINDOW_SCALE)
    card = chart_region(clip.shape, chart_quad)
    on_card = leaf & card
    if on_card.any():
        n, lab = cv2.connectedComponents(leaf.astype(np.uint8), connectivity=8)
        outside = np.zeros(n, bool)
        outside[np.unique(lab[leaf & ~card])] = True
        outside[0] = False
        leaf &= ~card | outside[lab]
    return cv2.morphologyEx(leaf.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def leaf_and_glare(rgb01, clip, px_per_cm, chart_quad=None, thr=0.08, attach=None):
    """→ (잎 마스크 uint8, 잎에 붙은 포화 덩어리 bool). attach: 잎에 붙일지 볼 포화 마스크(기본 clip)."""
    mask = leaf_mask(rgb01, clip, chart_quad, thr)
    if np.isfinite(px_per_cm) and px_per_cm > 0:
        return mask, glare_on_leaf(mask.astype(bool), clip if attach is None else attach, px_per_cm)
    return mask, np.zeros(clip.shape, bool)


FRACTAL_MIN_CM = 2.0     # 맞닿지 않은 가장자리가 이보다 짧으면 프랙털 차원을 안 냄
FRACTAL_CM = (0.1, 0.2, 0.4, 0.8)   # 박스 계수 상자 크기 (cm): 잎 가장자리 굴곡 척도, 잎 수·잎 모양 척도(> 1 cm)는 뺌
EDGE_PX = 2              # 이 거리 안에 다른 개체(옆 식물·덩어리)가 있는 가장자리는 프랙털 차원에서 뺌
NO_LABEL = 1_000_000_000


def _other_near(lab):
    """픽셀마다 (EDGE_PX 안의 가장 큰 라벨, 가장 작은 0 아닌 라벨) — 가장자리 점 옆에 다른 개체가 있는지 볼 때."""
    k = np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)
    lab = np.asarray(lab, np.int32)
    big = NO_LABEL
    mx = cv2.dilate(lab.astype(np.float32), k)
    mn = cv2.erode(np.where(lab > 0, lab, big).astype(np.float32), k)
    return mx, mn


def box_dimension(x, y, ppc, sizes_cm=FRACTAL_CM):
    """윤곽 점들(px)의 박스 계수 프랙털 차원: 상자 크기 s마다 점이 든 상자 수 N(s)를 세고 log N 대 log(1/s)의 기울기.
    격자 위치에 따른 흔들림을 줄이려고 상자마다 네 가지 어긋남(0, s/2)의 평균 N을 쓴다. 매끈한 선 ≈ 1, 복잡할수록 커짐."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sz = np.array(sizes_cm) * ppc
    sz = sz[sz >= 1.5]
    if len(sz) < 3 or len(x) < 10:
        return np.nan
    ns = []
    for s_ in sz:
        n = [len(np.unique(np.c_[np.floor((x + ox) / s_), np.floor((y + oy) / s_)], axis=0))
             for ox in (0, s_ / 2) for oy in (0, s_ / 2)]
        ns.append(np.mean(n))
    return float(-np.polyfit(np.log(sz), np.log(ns), 1)[0])


def shape_metrics(m, k, near, ppc):
    """식물 하나의 모양 (위에서 본 투영):
      solidity    = 투영면적 ÷ 볼록껍질(고무줄로 감싼 모양) 면적. 잎이 좁아지거나 말리거나 오므라들면 줄어든다.
      fractal_dim = 윤곽 프랙털 차원 (박스 계수법, 상자 0.1–0.8 cm; Bruno et al. 2008 Inf Sci 178:2722).
                    매끈한 가장자리 ≈ 1, 가장자리가 잘게 꼬불꼬불할수록 커진다. 옆 식물·덩어리와 맞닿은 경계와 사진
                    가장자리는 나눔 경계라 뺀다. 맞닿지 않은 가장자리가 FRACTAL_MIN_CM보다 짧으면 NaN.
    m: 그 식물 마스크(bool), k: 라벨 번호, near: _other_near 결과."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.nan, np.nan
    hull = cv2.convexHull(np.vstack(cs))
    sol = float(min(1.0, m.sum() / max(cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True), 1.0)))
    H, W = m.shape
    mx, mn = near
    pts = []
    for c in cs:
        if cv2.contourArea(c) < 0.5 * ppc ** 2:
            continue
        x, y = c[:, 0, 0], c[:, 0, 1]
        a, b = mx[y, x], mn[y, x]
        free = ~(((a > 0) & (a != k)) | ((b < NO_LABEL) & (b != k)))
        free &= (x > EDGE_PX) & (x < W - 1 - EDGE_PX) & (y > EDGE_PX) & (y < H - 1 - EDGE_PX)
        pts.append(np.c_[x[free], y[free]])
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    fd = box_dimension(pts[:, 0], pts[:, 1], ppc) if len(pts) >= FRACTAL_MIN_CM * ppc else np.nan
    return sol, fd


def plant_metrics(rgb01, px_per_cm, chart_quad=None, thr=0.08, n_plants=0, min_area_cm2=0.3, clip=None,
                  recovered=None, labels=False, tracker=None, time=None, prior=None):
    """clip: 색을 알 수 없는 픽셀 — RAW 센서 포화 중 되살리지 못한 것(없으면 JPEG에서 하얗게 날아간 픽셀).
    recovered: RAW에서 되살린 포화 픽셀(recover.py). 되살린 색이 초록(ExG)이면 잎으로 센다(면적).
    잎에 붙은 포화 덩어리(되살린 것 포함)는 예전처럼 면적에 넣는다.
    색 지표(L*a*b*·RGB·DGCI·색상각)는 센서가 직접 잰(포화되지 않은) 픽셀로만 낸다. 되살린 색은 주변 잎 색으로
    짐작한 값이라 햇빛 사진에서 잰 픽셀보다 노랗게 치우쳤다 (TG-7 11/05 12시 색상각 83° 대 87°; 빼면 하루 안
    색상각 흔들림 2.1° → 1.6°). glare_frac = 개체 중 포화(반사) 비율, recon_frac = 그중 되살린 비율 (면적·그림용).
    개체 나누기:
      - 기본은 0.8 cm 안의 잎을 한 개체로 묶고 위→아래 줄, 왼→오른쪽 순서로 P1, P2 …
      - tracker(track.Tracker)를 주면 시계열로 앞 사진 자리를 따라 나누고 번호를 잇는다 (track.py; time = 촬영 시각).
      - prior = (라벨, {번호: 이름})이면 그 나눔을 이 크기에 맞춰 쓴다 (분석 때 나눈 것을 저장 그림에).
    labels=True면 (plants, mask, 라벨 그림)을 돌려준다 (plants[i]["label"]이 라벨 번호)."""
    rgb = np.asarray(rgb01, dtype=np.float32)
    h, w = rgb.shape[:2]
    clip = (rgb.min(-1) >= JPEG_WHITE) if clip is None else np.asarray(clip, bool)
    rec = np.zeros(clip.shape, bool) if recovered is None else np.asarray(recovered, bool)
    sat = clip | rec                                    # 포화됐던 픽셀 전부
    rec_leaf = rec & exg_mask(rgb, thr)                 # 되살린 색이 잎 색인 것
    mask, gl = leaf_and_glare(rgb, clip, px_per_cm, chart_quad, thr, attach=sat)
    mask |= gl.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if not np.isfinite(px_per_cm) or px_per_cm <= 0:
        return ([], mask, np.zeros(mask.shape, np.int32)) if labels else ([], mask)
    one = np.ones((3, 3), np.uint8)
    glare = cv2.dilate(sat.astype(np.uint8), one).astype(bool)                       # 포화(반사) + 번진 테두리
    unknown = glare                                                                  # 색에서 뺄 곳 = 포화됐던 곳 전부
    lin = srgb_to_linear(rgb)
    names = None
    if tracker is not None:                            # 시계열: 앞 사진 자리를 따라 나눔 (track.py)
        lab, names = tracker.assign(mask > 0, rgb, lin, px_per_cm, time, None, min_area_cm2 * px_per_cm ** 2)
    elif prior is not None:                            # 분석 때 나눈 것을 이 크기에
        from .track import split_like
        lab, names = split_like(mask > 0, lin, px_per_cm, None, *prior, min_px=min_area_cm2 * px_per_cm ** 2)
    else:
        grow = int(max(3, px_per_cm * 0.8))            # 0.8 cm 안의 잎은 같은 개체로 묶음
        _, lab = cv2.connectedComponents(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))))
        lab = lab * mask
    plants = []
    near = None
    for i in np.unique(lab[lab > 0]):
        if names is not None and i not in names:
            continue
        m = lab == i
        area = m.sum() / px_per_cm ** 2
        if area < min_area_cm2:
            continue
        if near is None:
            near = _other_near(lab)
        sol, fd = shape_metrics(m, i, near, px_per_cm)
        tips = tip_summary(leaf_tips(m, px_per_cm, i, near))   # 잎 끝 단위 모양 (tips.py)
        clean = m & ~unknown
        color = dict.fromkeys(("L", "a", "b", "C", "h", "R", "G", "B", "dgci", "hue"), np.nan)
        if clean.sum() >= 20:                           # 거의 다 반사면 색은 비움 (면적은 남김)
            pix = rgb[clean]
            color["L"], color["a"], color["b"] = (float(v) for v in srgb_to_lab_d50(pix).mean(0))
            color["C"] = float(np.hypot(color["a"], color["b"]))                     # 채도 C*
            color["h"] = float(np.degrees(np.arctan2(color["b"], color["a"])) % 360)   # 색상각 h° (McGuire 1992)
            color["R"], color["G"], color["B"] = (float(v) for v in pix.mean(0) * 255)   # 보정된 sRGB 평균 (0–255)
            hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            color["dgci"] = float((((hsv[:, 0] - 60) / 60) + (1 - hsv[:, 1]) + (1 - hsv[:, 2])).mean() / 3)
            color["hue"] = float(np.median(hue_deg(lin[m & ~sat])))
        ys, xs = np.nonzero(m)
        plants.append({"area_cm2": float(area), **color, "solidity": sol, "fractal_dim": fd, **tips,
                       "glare_frac": float((m & glare).sum() / m.sum()),
                       "recon_frac": float((m & rec_leaf).sum() / m.sum()),
                       "cx": float(xs.mean() / w), "cy": float(ys.mean() / h), "label": int(i),
                       **({"id": names[i]} if names is not None else {})})
    plants.sort(key=lambda p: -p["area_cm2"])
    if n_plants:
        plants = plants[:n_plants]
    plants.sort(key=lambda p: (round(p["cy"] * 3), p["cx"]))   # 위→아래 줄, 왼→오른쪽
    if names is None:
        for k, p in enumerate(plants, 1):
            p["id"] = f"P{k}"
    keep = np.isin(lab, [p["label"] for p in plants])
    if labels:
        return plants, keep.astype(np.uint8), np.where(keep, lab, 0).astype(np.int32)
    return plants, keep.astype(np.uint8)


def track_ids(frames):
    """첫 프레임의 개체 위치를 기준으로 이후 프레임 개체에 같은 ID를 붙인다(가장 가까운 중심)."""
    base = next((f.plants for f in frames if f.plants), None)
    if not base:
        return
    for f in frames:
        used = set()
        for p in sorted(f.plants, key=lambda p: -p["area_cm2"]):
            dist = [(np.hypot(p["cx"] - b["cx"], p["cy"] - b["cy"]), b["id"]) for b in base if b["id"] not in used]
            if dist and min(dist)[0] < 0.15:
                p["id"] = min(dist)[1]
                used.add(p["id"])
            else:
                p["id"] = p["id"] + "*"            # 기준 프레임에 없던 덩어리


def overlay(rgb_u8, mask, plants):
    img = np.asarray(rgb_u8).copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (255, 0, 255), max(1, img.shape[1] // 500))
    h, w = img.shape[:2]
    for p in plants:
        cv2.putText(img, p["id"], (int(p["cx"] * w), int(p["cy"] * h)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 1200), (255, 255, 255), max(2, w // 600), cv2.LINE_AA)
    return img
