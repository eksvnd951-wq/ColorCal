"""식물 나누기·따라가기 (시계열) — 자라서 옆 덩어리와 닿아도 식물마다 번호·면적이 이어지게.

예전에는 사진마다 잎 마스크를 0.8 cm 안이면 한 개체로 묶었다(팽창). 번호는 첫 사진 중심에 가장 가까운 것에 붙였다
(plant.track_ids). 식물이 자라 바닥 매트·트레이 밖 모종·옆 포기와 0.8 cm 안으로 가까워지거나 닿으면 한 덩어리가 됐다.
그래서 번호가 빠지거나 면적이 2–3배로 뛰었다: TG-7 11/04 오전 P12 + 매트 92 cm², 11/05 아침 P11 + 오른쪽 모종
69 cm², 11/05 아침 P8이 P2로 잡힘.

이제는 앞 사진에서 개체마다 차지했던 자리로 이번 사진의 잎 픽셀을 나눈다. 앞 자리는 카메라가 움직인 만큼(estimate_shift) 옮긴다.
'앞 자리'는 바로 앞 한 장이 아니라 최근 하루(MEM_DAYS) 동안 차지했던 자리 전부다. 한낮 반사로 잎 일부가 안 보이다가 다음 날
아침에 돌아와도 그 식물의 자리로 본다 (TG-7: 14–16시에 3–5 cm²가 빠졌다 돌아옴).
  1. 잎 마스크를 이어진 조각으로 나눈다 (0.8 cm 묶기 전).
  2. 조각이 앞 자리 하나와 겹치면 그 개체다. 여럿과 겹치면 조각 안에서 앞 자리마다 동시에 1 px씩 넓혀 먼저 닿는 쪽이 갖는다.
     이때 개체는 자기 색과 맞는 픽셀로만 넓힌다. 그래서 매트 위로 뻗은 잎 끝은 가까운 매트가 아니라 그 식물이 갖는다.
     색이 맞는 훨씬 큰 개체와 닿은 작은 개체(넓이 ABSORB_MAX 이하: 흙 위 초록 점)는 닿아 있는 동안 큰 쪽의 일부로 센다.
  3. 개체마다 앞 자리에서 잎을 따라 GROW_CM까지만 넓힌다. 사진 사이 하루마다 GROW_DAY_CM를 더한다.
     색이 그 개체와 많이 다른 '덩어리'로는 넓히지 않는다 (낱 픽셀의 색 잡음은 무시; BIG_CM2 이상 뭉친 것만):
     - HUE_UP°보다 푸른 덩어리. 매트·이끼는 색상각 110–150°, 잎은 80–95°다.
     - HUE_DOWN°보다 붉은 덩어리.
     새로 넓힌 자리가 가는 목(NECK_CM)으로만 이어진 큰 덩어리면 뗀다 — 앞 사진에 없다가 닿은 채로 나타난 옆 식물의 잎이다.
  4. 남은 조각이 다음을 모두 만족하면 그 개체에 붙인다. 그늘에 끊겨 보인 잎, 2에서 멀어서 남은 잎이다.
     - 0.8 cm 안의 개체와 색이 맞는다.
     - 그 개체에 맞닿아 있으면 넓이가 그 개체의 ATTACH_MAX까지, 떨어져 있으면 DETACHED_MAX까지다.
       새로 나타난 큰 조각이 떨어져 있으면 옆 식물의 잎이다 (새 잎은 가운데서 나오지 떨어진 곳에 생기지 않는다).
     - 3에서 색 때문에 그 개체로부터 잘려 나온 조각이 아니다.
     이번 사진에 안 보인 개체의 앞 자리 근처(넓힐 거리 안)면 그 개체다. 나머지는 새 개체가 되고, 남은 조각끼리는 0.8 cm로 묶는다.
  5. 개체에서 떨어진 작은 조각(SPECK_CM2 미만)은 개체 중심에서 그 조각까지 선을 그어 본다 (_drop_specks).
     선이 잎이 아닌 곳(흙)을 SPECK_GAP_CM 넘게 지나면 잎 사이 흙 위의 초록 점(펄라이트·이끼)이라 뺀다.
     선이 거의 잎 위로만 가면(그늘에 끊겨 보인 잎 끝) 둔다. SPECK_TINY_CM2보다 작은 조각은 늘 뺀다. 첫 사진에도 한다.
화분 자리로 자르지 않는다. 화분 밖으로 뻗은 잎도 앞 자리에서 잎을 따라 이어지면 그 식물이다. 멀리(GROW_CM 넘게) 뻗었어도
그 식물 넓이의 절반보다 작고 색이 맞으면 4에서 다시 붙는다.

화분 안 식물만 표에 (pot_names): 화분은 식물을 '자르는' 데 쓰지 않고, 어느 개체가 실험 식물인지 고르는 데만 쓴다.
  - 사진마다 개체(POT_MIN_CM2 이상)의 중심에서 사방으로 선을 그어, 잎·흙을 지나 처음 '트레이'(검고 매끈한 회색, tray_pixels)가
    나오는 곳을 찾고 원을 맞춘다 (pot_circle). 화분에 심긴 식물이면 흙이 끝나는 둥근 테두리(반지름 4–5 cm)가 나온다.
    트레이 밖 모종(모종판 칸·철망)·매트에서는 원이 안 나온다.
  - 한 장에서는 빛에 따라 화분 6개 중 4–6개만 찾힌다. 그래서 모든 사진의 원을 모아 같은 자리에 거듭(POT_VOTES 비율 이상의 사진)
    나온 것만 화분으로 본다.
  - 화분마다 그 안에 중심이 있는 개체 중 가장 큰 것(넓이 × 보인 사진 수) 하나가 그 화분의 식물이다 (같은 화분의 이끼·점은 뺌).
    번호는 화분 순서(위→아래 줄, 왼→오른쪽)로 다시 붙인다: P1, P2 …
  - 화분을 하나도 못 찾으면 예전처럼 모든 개체를 표에 넣는다.
화분 밖 다듬기 (_trim_thin): 화분을 찾은 개체(처음 본 중심이 화분 안)는, 화분 원 밖의 자리 중 화분 안 몸과
OUT_NECK_CM보다 굵은 길로 이어지지 않은 곳을 뺀다. 잎몸은 넓어서 남고, 잎 끝에 가는 이음으로 붙은 철망 칸 사이 바닥(어두운
올리브색, 색상각이 잎과 같아 색으로는 못 가름)·모종판 모종·초록 띠는 떨어진다 (TG-7 2차 11/10 P1: 9.6 cm²).
이음은 모든 잎 픽셀로 따지므로, 옆 식물 잎 위로 이어진 잎은 남는다. 화분 안은 다듬지 않는다.
(중심에서 곧은 선만 잇는 '별 모양'은 쓰지 않는다: 잎자루가 좁고 잎몸이 넓어 선이 잎자루 옆 흙을 지나, 진짜 잎을 최대 40 cm² 깎았다.)
첫 사진은 앞 자리가 없어 0.8 cm 묶기를 쓴다. 다만 색상각이 많이 다른 큰 조각끼리는 묶지 않는다.
그래서 첫 사진에서 이미 맞닿은 같은 색 이웃(모종)은 나누지 못한다. 식물이 서로 떨어져 있을 때 촬영을 시작하면 된다.

첫 사진에 없던 덩어리(별표):
  - 서로 맞닿고 색이 맞으면 하나로 합친다 (매트가 빛에 따라 조각나도 번호가 늘지 않게).
  - 하루(EXPIRE_DAYS) 넘게 안 보이면 잊는다 (그 자리로 자란 식물 잎을 뺏지 않게).
  - 표에는 다음을 모두 만족할 때부터 넣는다 (가장자리에 걸친 것은 넓이가 의미 없고, 매트·이끼는 식물이 아님):
    사진 가장자리에 닿지 않는다 · NEW_MIN_CM2 이상이다 · 색상각이 첫 사진 개체들(넓이 가중 중앙값)에서 NEW_HUE° 안이다 ·
    앞 사진에도 있었다 (한 장에만 잡힌 것은 뺌).
"""
import cv2
import numpy as np

GROUP_CM = 0.8        # 이 거리 안의 조각은 같은 개체일 수 있음 (그늘·반사에 끊겨 보인 잎)
HUE_UP = 35.0         # 개체 색상각보다 이만큼 넘게 푸르면 다른 것 (매트·이끼; 잎 안 99%는 +12° 안)
HUE_DOWN = 45.0       # 이만큼 넘게 붉으면 다른 것 (노랗게 뜬 잎 60–70°는 같은 식물로 둠)
GROW_CM = 2.0         # 앞 자리에서 잎을 따라 이만큼까지는 같은 개체 (자람·잎 움직임; 밤사이 면적 +34% ≈ 둘레 0.5 cm)
GROW_DAY_CM = 1.5     # 사진 사이 하루마다 더함 (카드 오류 등으로 빈 날)
EXPORT_GROW_CM = 0.5  # 저장 그림(큰 해상도)에서 분석 때 나눈 자리를 쓸 때 (해상도 차이만)
BIG_CM2 = 0.3         # 색상각을 믿을 만큼 큰 조각 (작은 점은 색이 흔들림)
SOLID_CM = 0.05       # 색이 다른 '덩어리': 이 반지름으로 깎아도 남고 BIG_CM2 이상
NECK_CM = 0.3         # 이보다 좁게만 이어진 새 자리의 큰 덩어리는 다른 식물 (처음 닿은 옆 식물의 잎)
MIN_OVERLAP = 0.03    # 앞 자리와 겹친 것으로 볼 최소 비율 (조각·앞 자리 중 작은 쪽 넓이 대비)
ATTACH_MAX = 0.5      # 남은 조각이 개체에 맞닿아 있을 때(멀리 뻗은 잎): 그 개체 넓이 대비 이 비율까지 붙임
DETACHED_MAX = 0.1    # 떨어져 있을 때(그늘에 끊긴 잎 조각): 이 비율까지만. 새로 나타난 큰 조각은 옆 식물의 잎
                      # (TG-7 11/05 아침 트레이 밖 모종 잎 5.5 cm²가 0.8 cm 안에 나타남 = 식물의 19%)
ABSORB_MAX = 0.1      # 큰 개체에 닿은, 색이 맞는 작은 개체(넓이가 이 비율 이하)는 닿아 있는 동안 큰 쪽의 일부
LOW_CHROMA = 0.1      # (최대−최소)/합 이 이하인 회색 픽셀은 색상각을 안 씀
NEW_MIN_CM2 = 1.0     # 첫 사진에 없던 덩어리는 이 넓이 이상이고 사진 가장자리에 안 닿아야 표에 넣음
NEW_HUE = 20.0        # 그리고 색상각이 첫 사진 식물 색에서 이 안 (이끼 110–130°, 매트 132–150°는 뺌; 잎 76–92°)
MEM_DAYS = 1.0        # 개체의 '앞 자리' = 이 기간 안에 차지했던 자리 전부. 한낮 반사로 안 보이던 잎이 다음 날 아침
MEM_FRAMES = 6        # 돌아와도 그 식물의 자리다 (TG-7 14시 → 다음 날 8시 = 18시간). 촬영 시각이 없으면 사진 수로
EXPIRE_DAYS = 1.0     # 첫 사진에 없던 덩어리가 이 기간 넘게 안 보이면 잊음
EXPIRE_FRAMES = 5     # 촬영 시각이 없을 때는 사진 수로
SHIFT_K = 2           # 카메라 이동 추정은 1/2 크기에서
SHIFT_MAX = 0.15      # 이 범위(사진 폭·높이 비율) 안에서만 이동을 찾음
SHIFT_GAIN = 0.05     # 옮긴 자리의 상관계수가 제자리보다 이만큼은 높아야 이동으로 받아들임
NO_TIME_DAYS = 0.5    # 촬영 시각이 없을 때 사진 사이 간격으로 볼 날 수
SPECK_CM2 = 1.0       # 개체에서 떨어진 이보다 작은 조각만 중심선 검사 (흙 위 점은 대개 0.1 cm² 아래; 큰 조각은 가려진 잎)
SPECK_GAP_CM = 0.3    # 중심 → 조각 선이 잎이 아닌 곳을 이보다 길게 지나면 흙 위 점 (TG-7 2차 11/05–06: 점 대부분 0.3 cm 넘음)
SPECK_TINY_CM2 = 0.05 # 떨어진 조각이 이보다 작으면 선과 상관없이 뺌 (잎 가장자리 옆 흙 알갱이; 잎 조각이라도 넓이는 무시할 만함)
TRAY_V = 0.35         # 트레이 픽셀: 보정 sRGB 가장 밝은 채널이 이 아래 (트레이 0.15–0.2, 화분 속 0.04, 흙 0.35–0.42)
TRAY_CHROMA = 0.3     # 색이 없고 ((최대−최소)/최대; 흙·매트·잎은 0.45 넘음)
TRAY_SD = 0.035       # 둘레(약 0.33 cm)의 밝기 표준편차가 이 아래 (흙의 펄라이트 알갱이, 철망 무늬는 넘음)
POT_RAYS = 72         # 식물 중심에서 그을 선 (5°마다)
POT_REACH_CM = 9.0    # 선 길이
POT_RUN_CM = 0.25     # 트레이 픽셀이 이만큼 이어져야 테두리 (흙 속 그늘진 틈은 짧음)
POT_TOL_CM = 0.4      # 원에서 이만큼 안의 점만 맞음 (잎이 테두리를 덮은 선은 더 멀리서 닿음)
POT_INLIERS = 0.4     # 원에 맞는 선이 이 비율 이상
POT_RMIN_CM, POT_RMAX_CM = 3.0, 8.0   # 화분 반지름 (TG-7 트레이 4.4–5.0 cm; 모종판 칸은 2 cm 안)
POT_OFF = 0.5         # 원 중심이 식물 중심에서 반지름의 이 비율 안
POT_MIN_CM2 = 1.0     # 이 넓이 이상인 개체만 화분을 찾음
POT_VOTES = 0.1       # 같은 자리의 원이 이 비율 이상의 사진(최소 2장)에서 나와야 화분
POT_SAME = 0.6        # 원 중심끼리 / 개체 중심과 화분 중심이 반지름의 이 비율 안이면 같은 화분
ABSORB_HUE = True     # 화분 안 합치기는 색상각이 맞는 개체만 (이끼는 따로)
OUT_NECK_CM = 0.3     # 화분 밖에서는 이보다 가는 이음 너머를 그 식물로 안 봄 (철망 칸 사이로 비친 바닥, 모종판 모종, 띠)


def pixel_hue(lin, mask, unknown=None, ppc=None):
    """잎 픽셀의 색상각(도, 선형 RGB; plant.hue_deg). 마스크 밖은 NaN.
    회색 픽셀(흰 반사)과 unknown 픽셀은 둘레 잎 픽셀의 평균(0.1 → 0.3 → 0.9 cm로 넓혀 감)으로 채운다.
    가장 가까운 픽셀 하나의 값으로 채우면, 넓은 반사 자리가 가장자리의 흙 픽셀 하나의 색을 받아 통째로 '색이 다른 덩어리'가
    됐다 (TG-7 11/03 12시: 잎의 12%가 그렇게 잘려 나감). 보정 사진은 잎 위 포화 자리를 이미 잎 색으로 채워 두므로
    (recover.py) 식물 나누기에는 unknown 없이 보이는 색을 그대로 쓴다."""
    from .plant import hue_deg
    out = np.full(np.shape(mask), np.nan, np.float32)
    m = np.asarray(mask, bool)
    known = m if unknown is None else m & ~np.asarray(unknown, bool)
    if known.any():
        px = np.asarray(lin, np.float32)[known]
        c = (px.max(1) - px.min(1)) / (px.sum(1) + 1e-6)
        h = hue_deg(px).astype(np.float32)
        h[c < LOW_CHROMA] = np.nan
        out[known] = h
    ok = np.isfinite(out)
    need = m & ~ok
    if ok.any() and need.any():
        val, w = np.where(ok, out, 0).astype(np.float32), ok.astype(np.float32)
        for cm in (0.1, 0.3, 0.9):
            sig = max(1.0, cm * (ppc if ppc and np.isfinite(ppc) else 20.0))
            den = cv2.GaussianBlur(w, (0, 0), sig)
            fill = need & (den > 0.02)
            if fill.any():
                out[fill] = cv2.GaussianBlur(val, (0, 0), sig)[fill] / den[fill]
                need &= ~fill
            if not need.any():
                break
        if need.any():                                           # 그래도 남으면 가장 가까운 값
            _, idx = cv2.distanceTransformWithLabels((~ok).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
            out = np.where(need, out[ok][idx - 1], out)
    return out


def _compat(h, hk):
    """색상각 h가 개체 색상각 hk와 맞는지 (모르면 맞는 것으로)."""
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(h) | ~np.isfinite(hk) | ((h <= hk + HUE_UP) & (h >= hk - HUE_DOWN))


def _label_median(lab, val, n):
    """라벨마다 val 중앙값(NaN 뺌) → 길이 n 배열, 값이 없으면 NaN."""
    out = np.full(n, np.nan)
    ok = (lab > 0) & np.isfinite(val)
    if not ok.any():
        return out
    lv, vv = lab[ok].astype(np.int64), val[ok].astype(np.float64)
    o = np.lexsort((vv, lv))
    lv, vv = lv[o], vv[o]
    s = np.flatnonzero(np.r_[True, lv[1:] != lv[:-1]])
    e = np.r_[s[1:], lv.size]
    out[lv[s]] = vv[(s + e - 1) // 2]
    return out


def _boxes(lab, pad=1):
    """라벨마다 둘러싼 상자 {라벨: (행 slice, 열 slice)} (0 제외)."""
    flat = lab.ravel()
    idx = np.flatnonzero(flat)
    if not idx.size:
        return {}
    o = np.argsort(flat[idx], kind="stable")
    idx = idx[o]
    lv = flat[idx]
    ys, xs = np.divmod(idx, lab.shape[1])
    s = np.flatnonzero(np.r_[True, lv[1:] != lv[:-1]])
    y0, y1 = np.minimum.reduceat(ys, s), np.maximum.reduceat(ys, s)
    x0, x1 = np.minimum.reduceat(xs, s), np.maximum.reduceat(xs, s)
    return {int(k): (slice(max(a - pad, 0), b + pad + 1), slice(max(c - pad, 0), d + pad + 1))
            for k, a, b, c, d in zip(lv[s], y0, y1, x0, x1)}


def _nearest(lab):
    """라벨 그림 → (픽셀마다 가장 가까운 라벨 픽셀까지 거리 px, 그 라벨). 라벨이 하나도 없으면 (inf, 0)."""
    flat = lab.ravel()
    on = np.flatnonzero(flat > 0)
    if on.size == 0:
        return np.full(lab.shape, np.inf, np.float32), np.zeros(lab.shape, np.int32)
    dist, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    return dist, flat[on][idx - 1].astype(np.int32)


def _pairs(lab, max_d):
    """max_d px 안으로 가까운 라벨 쌍 → [(a, b, 거리)] 가까운 순. 보로노이 경계 양쪽 거리의 합으로 잰다."""
    dist, near = _nearest(lab)
    rows = []
    for a, b, da, db in ((near[:, :-1], near[:, 1:], dist[:, :-1], dist[:, 1:]),
                         (near[:-1], near[1:], dist[:-1], dist[1:])):
        sel = a != b
        d = da[sel] + db[sel] + 1.0
        ok = d <= max_d
        if ok.any():
            rows.append(np.stack([np.minimum(a[sel], b[sel])[ok], np.maximum(a[sel], b[sel])[ok], d[ok]], 1))
    if not rows:
        return []
    p = np.concatenate(rows)
    p = p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))]
    p = p[np.r_[True, (p[1:, 0] != p[:-1, 0]) | (p[1:, 1] != p[:-1, 1])]]
    p = p[np.argsort(p[:, 2], kind="stable")]
    return [(int(a), int(b), float(d)) for a, b, d in p]


def _touching(lab, lo=0):
    """맞닿은(8방향) 라벨 쌍 {(a, b)} — 둘 다 lo보다 큰 것만."""
    out = set()
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:]), (lab[:-1, :-1], lab[1:, 1:]), (lab[:-1, 1:], lab[1:, :-1])):
        sel = (a != b) & (a > lo) & (b > lo)
        if sel.any():
            p = np.unique(np.stack([np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])], 1), axis=0)
            out.update((int(x), int(y)) for x, y in p)
    return out


def group_pieces(mask, hue, ppc, base=0):
    """잎 마스크 → (개체 라벨 base+1…, 개체 수). 0.8 cm 안의 조각끼리 묶는다.
    큰 조각 무리끼리 색상각(넓이 가중 평균)이 HUE_UP°보다 많이 다르면 묶지 않는다. 작은 점은 색을 안 따진다."""
    n, P = cv2.connectedComponents(np.asarray(mask, np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(P.shape, np.int32), 0
    area = np.bincount(P.ravel(), minlength=n).astype(np.float64)
    h = _label_median(P, hue, n)
    known = (area >= BIG_CM2 * ppc ** 2) & np.isfinite(h)
    hs = np.where(known, np.nan_to_num(h) * area, 0.0)
    ha = np.where(known, area, 0.0)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in _pairs(P, GROUP_CM * ppc):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if ha[ra] > 0 and ha[rb] > 0 and abs(hs[ra] / ha[ra] - hs[rb] / ha[rb]) > HUE_UP:
            continue
        parent[rb] = ra
        hs[ra] += hs[rb]
        ha[ra] += ha[rb]
    roots = np.array([find(i) for i in range(n)])
    uniq = np.unique(roots[1:])
    lut = np.zeros(n, np.int32)
    lut[1:] = np.searchsorted(uniq, roots[1:]) + 1 + base
    return lut[P], len(uniq)


def _geodesic(seed, allowed, steps):
    """seed에서 allowed 안으로 1 px씩(8방향) steps번까지 넓힌 자리 (seed는 늘 포함)."""
    r = seed.astype(np.uint8)
    al = (allowed | seed).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(int(np.ceil(steps))):
        nr = cv2.dilate(r, k3) & al
        if np.array_equal(nr, r):
            break
        r = nr
    return r.astype(bool)


def _linked(region, seed):
    """region 안에서 seed와 이어진(8방향) 곳 전부."""
    n, C = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(C[seed & region])] = True
    keep[0] = False
    return keep[C]


def _solid(bad, ppc):
    """색이 다른 픽셀 중 덩어리진 것만 (낱 픽셀·가는 줄 = 잡음은 뺌): SOLID_CM으로 깎아도 남고 BIG_CM2 이상인 덩어리와
    거기 이어진 색 다른 픽셀."""
    if not bad.any():
        return bad
    r = max(1, int(round(SOLID_CM * ppc)))
    core = cv2.erode(bad.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if not core.any():
        return np.zeros(bad.shape, bool)
    n, lab = cv2.connectedComponents(bad.astype(np.uint8), connectivity=8)
    area = np.bincount(lab.ravel(), minlength=n)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[core > 0])] = True
    keep &= area >= BIG_CM2 * ppc ** 2
    keep[0] = False
    return keep[lab]


def _without_specks(ks, area, obj_hue):
    """한 조각에 겹친 개체들 중, 색이 맞는 훨씬 큰 개체(넓이 1/ABSORB_MAX배 이상)와 함께 있는 작은 것은 뺀다.
    식물 옆 흙 위의 초록 점(펄라이트·이끼 점)이 따로 개체로 잡혀 있다가 잎이 그 위로 자라면, 점이 잎의 일부를 차지했다
    (TG-7: 0.3 cm² 점이 잎 2.6 cm²를, 다른 점이 잎 끝 5 cm²를 가져감). 닿아 있는 동안은 큰 쪽의 일부로 센다."""
    ks = np.asarray(ks)
    if len(ks) < 2:
        return ks
    a = area[ks].astype(float)
    h = np.array([obj_hue.get(int(k), np.nan) for k in ks], float)
    keep = np.ones(len(ks), bool)
    for t in range(len(ks)):
        big = (a * ABSORB_MAX >= a[t]) & _compat(h[t], h) & _compat(h, h[t])
        keep[t] = not big.any()
    return ks[keep] if keep.any() else ks


def _behind_neck(reach, seed, ppc):
    """새로 넓힌 자리 중 '가는 목(NECK_CM보다 좁은 이음) 너머의 큰 덩어리' — 처음 닿은 옆 식물의 잎.
    앞 자리(seed)와 굵게 이어진 곳은 그 식물이다. 가늘게만 이어진 새 자리는 앞 자리 넓이의 DETACHED_MAX보다 클 때만 뗀다
    (작은 것은 잎 끝·가장자리). TG-7 11/05 아침: 트레이 밖 모종 잎 5.5 cm²가 0.2 cm 폭 줄기로 P11 잎 끝에 이어져 나타남."""
    none = np.zeros(reach.shape, bool)
    lim = DETACHED_MAX * seed.sum()
    if (reach & ~seed).sum() <= lim:
        return none
    r = max(1, int(round(NECK_CM * ppc / 2)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(reach.astype(np.uint8), ker)
    n, C = cv2.connectedComponents(core, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(C[seed])] = True
    keep[0] = False
    if not keep.any():                                           # 앞 자리가 목보다 가늘면(아주 작은 식물) 판단 안 함
        return none
    thick = cv2.dilate(keep[C].astype(np.uint8), ker).astype(bool)
    far = reach & ~thick & ~seed
    if not far.any():
        return none
    m, X = cv2.connectedComponents(far.astype(np.uint8), connectivity=8)
    big = np.bincount(X.ravel(), minlength=m) > lim
    big[0] = False
    return big[X]


def _compete(sub, seeds, hue=None, obj_hue=None):
    """sub(이어진 조각) 안에서 표지마다 동시에 1 px씩 넓혀 먼저 닿는 쪽이 갖는다 → 라벨.
    hue·obj_hue가 있으면 먼저 개체마다 자기 색과 맞는 픽셀로만 넓히고(매트 위 잎 끝은 식물이), 남은 픽셀은 색을 안 따진다."""
    lab = np.zeros(sub.shape, np.int32)
    use_hue = hue is not None and bool(obj_hue)
    for k, m in seeds:
        s = m & sub & (lab == 0)
        if use_hue:                                              # 앞 자리 중 지금도 그 개체 색인 곳에서 시작
            c = s & _compat(hue, obj_hue.get(k, np.nan))         # (매트 앞 자리 위로 뻗은 잎은 매트의 시작점이 아님)
            s = c if c.any() else s
        lab[s] = k
    todo = sub & (lab == 0)
    if not todo.any():
        return lab
    k3 = np.ones((3, 3), np.uint8)
    top = int(lab.max()) + 1
    hk = np.full(top + 1, np.nan, np.float32)
    if use_hue:
        for k, _ in seeds:
            hk[k] = obj_hue.get(k, np.nan)
    for by_hue in ((True, False) if use_hue else (False,)):
        while todo.any():
            f = lab.astype(np.float32)
            hi = cv2.dilate(f, k3).astype(np.int32)                                   # 이웃 중 가장 큰 라벨
            lo = (-cv2.dilate(np.where(lab > 0, -f, -float(top)), k3)).astype(np.int32)   # 가장 작은 라벨 (없으면 top)
            lo[lo >= top] = 0
            ok_hi, ok_lo = todo & (hi > 0), todo & (lo > 0)
            if by_hue:
                ok_hi &= _compat(hue, hk[hi])
                ok_lo &= _compat(hue, hk[lo])
            new = ok_hi | ok_lo
            if not new.any():
                break
            lab[ok_lo] = lo[ok_lo]
            lab[ok_hi] = hi[ok_hi]
            todo &= ~new
    return lab


def _drop_specks(lab, ppc):
    """개체에서 떨어진 작은 조각(SPECK_CM2 미만) 중, 아주 작거나(SPECK_TINY_CM2) 개체 중심(가장 큰 조각의 중심)에서 그 조각의 가장 가까운 점까지 그은 선이
    잎이 아닌 곳을 SPECK_GAP_CM 넘게 지나는 것은 뺀다(0) — 잎 사이 흙 위의 초록 점. 선이 거의 잎 위로만 가면 둔다."""
    leaf = lab > 0
    out = None
    for k, bx in _boxes(lab, pad=0).items():
        n, C, st, cen = cv2.connectedComponentsWithStats((lab[bx] == k).astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        body = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cx, cy = cen[body]
        M = leaf[bx]
        for j in range(1, n):
            if j == body or st[j, cv2.CC_STAT_AREA] >= SPECK_CM2 * ppc ** 2:
                continue
            x0, y0, w, h = st[j, :4]
            ys, xs = np.nonzero(C[y0:y0 + h, x0:x0 + w] == j)
            xs, ys = xs + x0, ys + y0
            d = np.hypot(xs - cx, ys - cy)
            i = int(np.argmin(d))
            m = int(np.ceil(d[i])) + 1
            t = np.linspace(0.0, 1.0, max(m, 2))
            sx = np.rint(cx + t * (xs[i] - cx)).astype(int)
            sy = np.rint(cy + t * (ys[i] - cy)).astype(int)
            gap = np.count_nonzero(~M[sy, sx]) * d[i] / max(len(t) - 1, 1) / ppc
            if gap > SPECK_GAP_CM or st[j, cv2.CC_STAT_AREA] < SPECK_TINY_CM2 * ppc ** 2:
                if out is None:
                    out = lab.copy()
                out[bx][C == j] = 0
    return lab if out is None else out


def _trim_thin(lab, circles, ppc):
    """circles: {개체 번호: (x, y, r) 그 개체의 화분 원}. 화분 원 밖의 개체 자리 중, 화분 안 몸과 OUT_NECK_CM보다 굵은 길로
    이어지지 않은 곳을 뺀다(0). 길은 모든 잎 픽셀(다른 개체 포함)로 따진다."""
    r = max(1, int(round(OUT_NECK_CM * ppc / 2)))
    U = (lab > 0).astype(np.uint8)
    O = cv2.morphologyEx(U, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    C = cv2.connectedComponents(O, connectivity=8)[1]
    H, W = lab.shape
    one = np.ones((3, 3), np.uint8)
    out = None
    for k, bx in _boxes(lab, pad=0).items():
        if k not in circles:
            continue
        px, py, pr = circles[k]
        m = lab[bx] == k
        yy = np.arange(bx[0].start, bx[0].stop)[:, None]
        xx = np.arange(bx[1].start, bx[1].stop)[None, :]
        inpot = (xx - px) ** 2 + (yy - py) ** 2 <= pr ** 2
        far = m & ~inpot
        if not far.any():
            continue
        ids = np.unique(C[bx][m & inpot & (O[bx] > 0)])
        ids = ids[ids > 0]
        if ids.size == 0:                                        # 화분 안 몸이 안 보이면 건드리지 않음
            continue
        y0, y1 = max(bx[0].start - r - 2, 0), min(bx[0].stop + r + 2, H)
        x0, x1 = max(bx[1].start - r - 2, 0), min(bx[1].stop + r + 2, W)
        keep = np.isin(C[y0:y1, x0:x1], ids).astype(np.uint8)
        Ub = U[y0:y1, x0:x1]
        for _ in range(r + 1):                                   # 깎인 잎 가장자리·끝만 되살림 (가는 이음 너머는 안 감)
            keep = cv2.dilate(keep, one) & Ub
        keep = keep[bx[0].start - y0:bx[0].stop - y0, bx[1].start - x0:bx[1].stop - x0]
        drop = far & (keep == 0)
        if drop.any():
            if out is None:
                out = lab.copy()
            out[bx][drop] = 0
    return lab if out is None else out


def tray_pixels(rgb01, leaf, ppc):
    """트레이·화분 테두리처럼 '검고 매끈한 회색' 픽셀: 어둡고(TRAY_V) 색이 없고(TRAY_CHROMA) 둘레가 고르다(TRAY_SD).
    화분 흙(갈색, 펄라이트 알갱이), 잎, 철망(무늬), 매트(초록)는 아니다."""
    rgb = np.asarray(rgb01, np.float32)
    v = rgb.max(-1)
    chroma = (v - rgb.min(-1)) / (v + 1e-3)
    y = rgb @ np.float32([0.299, 0.587, 0.114])
    k = max(3, int(round(0.33 * ppc)) | 1)
    mu = cv2.blur(y, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(y * y, (k, k)) - mu * mu, 0))
    return (v < TRAY_V) & (chroma < TRAY_CHROMA) & (sd < TRAY_SD) & ~np.asarray(leaf, bool)


def _circle3(A, B, C):
    """세 점을 지나는 원 (배열마다) → (x, y, r). 한 줄 위면 r = inf."""
    ax, ay, bx, by, cx, cy = A[..., 0], A[..., 1], B[..., 0], B[..., 1], C[..., 0], C[..., 1]
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = np.where(d == 0, np.inf, np.hypot(ax - ux, ay - uy))
    return ux, uy, r


def _fit_circle(P, tol, tries=150):
    """점들에 원을 맞춘다 (RANSAC, 늘 같은 결과) → (x, y, r, 맞는 점 수) 또는 None."""
    if len(P) < 3:
        return None
    idx = np.random.default_rng(0).integers(0, len(P), (tries, 3))
    ux, uy, r = _circle3(P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]])
    ok = np.isfinite(r)
    if not ok.any():
        return None
    ux, uy, r = ux[ok], uy[ok], r[ok]
    res = np.abs(np.hypot(P[None, :, 0] - ux[:, None], P[None, :, 1] - uy[:, None]) - r[:, None])
    best = int(np.argmax((res < tol).sum(1)))
    inl = P[res[best] < tol]
    if len(inl) < 3:
        return None
    A = np.c_[2 * inl, np.ones(len(inl))]                        # 맞는 점들로 다시 맞춤 (최소제곱)
    s = np.linalg.lstsq(A, (inl ** 2).sum(1), rcond=None)[0]
    rr = float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0)))
    n = int((np.abs(np.hypot(P[:, 0] - s[0], P[:, 1] - s[1]) - rr) < tol).sum())
    return float(s[0]), float(s[1]), rr, n


def pot_circle(tray, c, ppc):
    """식물 중심 c (x, y)에서 사방(POT_RAYS)으로 선을 그어, 잎·흙을 지나 처음 트레이 픽셀이 POT_RUN_CM 이어지는 곳을 찾고
    그 점들에 원을 맞춘다 → (x, y, r) 또는 None. 화분에 심긴 식물이면 흙이 끝나는 둥근 테두리다.
    원이 화분 크기(POT_RMIN_CM–POT_RMAX_CM)이고, 선의 POT_INLIERS 이상이 맞고, 중심이 식물 중심 가까이(POT_OFF)여야 한다."""
    H, W = tray.shape
    ang = np.linspace(0, 2 * np.pi, POT_RAYS, endpoint=False)
    rs = np.arange(1, max(2, int(POT_REACH_CM * ppc)))
    X = c[0] + np.cos(ang)[:, None] * rs
    Y = c[1] + np.sin(ang)[:, None] * rs
    inside = (X >= 0) & (X <= W - 1) & (Y >= 0) & (Y <= H - 1)
    T = np.zeros(X.shape, bool)
    T[inside] = tray[np.rint(Y[inside]).astype(int), np.rint(X[inside]).astype(int)]
    run = max(2, int(round(POT_RUN_CM * ppc)))
    if T.shape[1] <= run:
        return None
    cs = np.cumsum(np.c_[np.zeros(len(ang), np.int32), T.astype(np.int32)], 1)
    full = (cs[:, run:] - cs[:, :-run]) == run                   # full[a, i]: i부터 run개가 모두 트레이
    has = full.any(1) & (full.argmax(1) > 0)
    first = full.argmax(1)
    a = np.arange(len(ang))
    P = np.c_[X[a, first], Y[a, first]][has]
    if len(P) < POT_INLIERS * POT_RAYS:
        return None
    fit = _fit_circle(P, POT_TOL_CM * ppc)
    if fit is None:
        return None
    x, y, r, n = fit
    if not (POT_RMIN_CM * ppc <= r <= POT_RMAX_CM * ppc) or n < POT_INLIERS * POT_RAYS \
            or np.hypot(x - c[0], y - c[1]) > POT_OFF * r:
        return None
    return x, y, r


def _rows(pts, r):
    """점들 (x, y)를 위→아래 줄, 왼→오른쪽 순서로 → 순서 인덱스. y가 r 넘게 벌어지면 다음 줄."""
    order = sorted(range(len(pts)), key=lambda i: pts[i][1])
    rows, cur, y0 = [], [], None
    for i in order:
        if y0 is not None and pts[i][1] - y0 > r:
            rows.append(cur)
            cur = []
        if not cur:
            y0 = pts[i][1]
        cur.append(i)
    if cur:
        rows.append(cur)
    return [i for row in rows for i in sorted(row, key=lambda i: pts[i][0])]


def split(mask, prior, hue, ppc, grow, obj_hue, next_id):
    """잎 마스크를 앞 자리(prior: 같은 크기 라벨, 이미 맞춘 것)로 나눈다 → (라벨, 다음 새 번호).
    grow: {번호: 넓힐 최대 px}, obj_hue: {번호: 색상각}. 앞 자리에 없던 개체는 next_id부터 번호."""
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, np.int32)
    if not mask.any():
        return out, next_id
    n, P = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    K = int(prior.max()) if prior.size else 0
    left = np.zeros(mask.shape, np.int32)                       # 색 때문에 잘려 나온 픽셀의 원래 개체
    if K > 0:
        sel = mask & (prior > 0)
        cnt = np.bincount(P[sel].astype(np.int64) * (K + 1) + prior[sel], minlength=n * (K + 1)).reshape(n, K + 1)
        parea = np.bincount(P.ravel(), minlength=n)
        oarea = np.bincount(prior.ravel(), minlength=K + 1)
        hit = cnt >= np.maximum(3, MIN_OVERLAP * np.minimum(parea[:, None], oarea[None, :]))
        hit[0] = False
        hit[:, 0] = False
        nk = hit.sum(1)
        lut = np.zeros(n, np.int32)
        one = np.flatnonzero(nk == 1)
        lut[one] = hit[one].argmax(1)
        out = lut[P]
        multi = np.flatnonzero(nk > 1)
        if multi.size:                                           # 여러 개체와 겹친 조각: 앞 자리에서 동시에 넓힘
            pbox = _boxes(np.where(np.isin(P, multi), P, 0))
            for i in multi:
                bx = pbox[int(i)]
                sub = P[bx] == i
                pr = prior[bx]
                ks = _without_specks(np.flatnonzero(hit[i]), oarea, obj_hue)
                o = out[bx]
                if len(ks) == 1:
                    o[sub] = ks[0]
                else:
                    res = _compete(sub, [(int(k), pr == k) for k in ks], hue[bx], obj_hue)
                    o[sub] = res[sub]
        for k, bx in _boxes(out).items():                        # 앞 자리에서 잎을 따라 넓힐 수 있는 데까지만
            A = out[bx] == k
            seed = A & (prior[bx] == k)
            if not seed.any():
                continue
            hk = obj_hue.get(k, np.nan)
            bad = _solid(A & ~_compat(hue[bx], hk), ppc) if np.isfinite(hk) else np.zeros(A.shape, bool)
            if bad.any() and (seed & ~bad).any():                # 앞 자리였어도 지금 색이 다른 덩어리(잎이 비켜 드러난 매트)는 뺌
                seed = seed & ~bad
            whole = _linked(A, seed)                             # 앞 자리와 이어진 곳 (색 안 따짐)
            body = _linked((A & ~bad) | seed, seed)              # 색이 다른 덩어리를 안 거치고 이어진 곳
            neck = _behind_neck(body, seed, ppc)
            cut = A & ~_geodesic(seed, body & ~neck, grow.get(k, GROW_CM * ppc))
            if cut.any():
                out[bx][cut] = 0
                left[bx][(cut & whole & ~body) | neck] = k       # 색에 막힌 곳·가는 목 너머는 4에서 다시 못 붙음
                                                                 # (멀어서 남은 곳은 붙을 수 있음)
    rest = mask & (out == 0)
    if rest.any() and K > 0:                                     # 남은 조각: 가까운 개체에 붙이거나 안 보인 개체의 자리
        m, Q = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
        qa = np.bincount(Q.ravel(), minlength=m)
        qh = _label_median(Q, hue, m)
        ka = np.bincount(out.ravel(), minlength=K + 1)
        kh = _label_median(out, hue, ka.size)
        forb = _label_mode(Q, left, m)
        gone = np.where(ka[prior] > 0, 0, prior)
        d_old, k_old = _closest(Q, m, *_nearest(gone)) if gone.any() else (np.full(m, np.inf), np.zeros(m, np.int64))
        lut = np.zeros(m, np.int32)
        reach = GROUP_CM * ppc
        qbox = _boxes(Q, pad=int(np.ceil(reach)) + 1)
        d_any = _closest(Q, m, *_nearest(out))[0]                # 가장 가까운 개체까지 (멀면 건너뜀)
        for j in range(1, m):
            big = qa[j] >= BIG_CM2 * ppc ** 2
            bx = qbox[j]
            ol = out[bx]
            cands = []
            if d_any[j] <= reach:                                # 0.8 cm 안의 개체들: 색이 맞는 쪽, 가까운 쪽부터
                d = cv2.distanceTransform((Q[bx] != j).astype(np.uint8), cv2.DIST_L2, 5)
                for k in np.unique(ol[(ol > 0) & (d <= reach)]):
                    cands.append((not bool(_compat(qh[j], kh[k])), float(d[ol == k].min()), int(k)))
            for bad_hue, dk, k in sorted(cands):
                cap = ATTACH_MAX if dk <= 1.5 else DETACHED_MAX   # 맞닿은 조각(멀리 뻗은 잎)은 넉넉히
                if k != forb[j] and qa[j] <= cap * ka[k] and not (big and bad_hue):
                    lut[j] = k
                    break
            if lut[j]:
                continue
            k = int(k_old[j])
            if k and d_old[j] <= grow.get(k, GROW_CM * ppc) and k != forb[j] and _compat(qh[j], obj_hue.get(k, np.nan)):
                lut[j] = k
        att = lut[Q]
        out = np.where(att > 0, att, out)
        rest = mask & (out == 0)
    if rest.any():                                               # 새 개체 (남은 조각끼리 0.8 cm 묶기)
        g, cnt = group_pieces(rest, hue, ppc, base=next_id - 1)
        out = np.where(g > 0, g, out)
        next_id += cnt
    return out, next_id


def _label_mode(Q, val, m):
    """Q 라벨마다 val(0 제외)의 최빈값 → 길이 m 배열 (없으면 0)."""
    out = np.zeros(m, np.int64)
    sel = (Q > 0) & (val > 0)
    if sel.any():
        vals, inv = np.unique(val[sel], return_inverse=True)
        cnt = np.bincount(Q[sel].astype(np.int64) * len(vals) + inv, minlength=m * len(vals)).reshape(m, len(vals))
        has = cnt.max(1) > 0
        out[has] = vals[cnt[has].argmax(1)]
    return out


def _closest(Q, m, dist, near):
    """Q 라벨마다 가장 가까운 (거리, 라벨) — _nearest 결과에서 조각 픽셀 중 거리가 가장 짧은 것."""
    dmin, kmin = np.full(m, np.inf), np.zeros(m, np.int64)
    sel = Q > 0
    ql, qd, qn = Q[sel], dist[sel], near[sel]
    if ql.size:
        o = np.lexsort((qd, ql))
        ql, qd, qn = ql[o], qd[o], qn[o]
        f = np.flatnonzero(np.r_[True, ql[1:] != ql[:-1]])
        dmin[ql[f]] = qd[f]
        kmin[ql[f]] = qn[f]
    return dmin, kmin


def _small_gray(rgb01):
    y = np.asarray(rgb01, np.float32) @ np.float32([0.299, 0.587, 0.114])
    return cv2.resize(y, (y.shape[1] // SHIFT_K, y.shape[0] // SHIFT_K), interpolation=cv2.INTER_AREA)


def estimate_shift(prev, cur):
    """앞 사진 → 이번 사진 장면 이동 (x, y, 작게 줄인 px). 이번(x) ≈ 앞(x − 이동). 미덥지 않으면 (0, 0).
    앞 사진의 가운데(가장자리 SHIFT_MAX 뺌)를 이번 사진에 대 보아 가장 닮은 자리(정규화 상관)를 찾는다.
    그 자리가 제자리보다 뚜렷이 더 닮아야(+SHIFT_GAIN) 이동으로 본다 — 식물이 자라거나 빛이 바뀐 것만으로는 안 옮긴다.
    (위상 상관은 식물이 자라 사진이 달라지면 헛값을 냈다.)"""
    if prev is None or prev.shape != cur.shape:
        return 0.0, 0.0
    h, w = cur.shape
    mx, my = int(SHIFT_MAX * w), int(SHIFT_MAX * h)
    if h - 2 * my < 16 or w - 2 * mx < 16:
        return 0.0, 0.0
    res = np.nan_to_num(cv2.matchTemplate(cur, prev[my:h - my, mx:w - mx], cv2.TM_CCOEFF_NORMED), posinf=0, neginf=0)
    _, best, _, loc = cv2.minMaxLoc(res)
    dx, dy = loc[0] - mx, loc[1] - my
    if (dx, dy) == (0, 0) or best < res[my, mx] + SHIFT_GAIN:
        return 0.0, 0.0
    return float(dx), float(dy)


class Tracker:
    """사진을 시간 순서로 넣으면(assign) 개체마다 같은 번호를 이어 붙인다.
    첫 사진 개체(넓이 min_px 이상)는 위→아래 줄, 왼→오른쪽 순서로 P1, P2 …
    나중에 생긴 개체는 이어지는 번호에 별표: P16*, P17* … (사진마다 바뀌지 않음; 표에 넣는 조건은 _name)."""

    def __init__(self):
        self.objs = {}            # 번호 → {"crop", "y0", "x0" (첫 사진 좌표), "hue", "time", "seq", "born",
                                  #         "hist": 최근 자리들 [(crop, y0, x0, time, seq)] (마지막 = 지금)}
        self.names = {}
        self.n_named = 0
        self.n_first = 0          # 첫 사진의 개체 수 (이 번호까지는 합치거나 잊지 않음)
        self.ref_hue = np.nan     # 첫 사진에서 이름 붙은 개체들의 색상각 (넓이 가중 중앙값) = '식물 색'
        self.next = 1
        self.prev = None
        self.off = np.zeros(2)    # 첫 사진 대비 장면 이동 (x, y px)
        self.shape = None
        self.seq = 0
        self.last = None          # 마지막 사진의 개체 라벨 (저장 그림용)
        self.shift = (0.0, 0.0)
        self.pot_votes = []       # 사진마다 찾은 화분 원 (x, y, r) — 첫 사진 좌표
        self.where = {}           # 번호 → [(중심 x, y — 첫 사진 좌표, 넓이 cm²)] 사진마다
        self.n_frames = 0

    def _recent(self, h, time, seq=None):
        """기억 h = (자리, y0, x0, 시각, 순번)가 아직 '앞 자리'로 쓸 만큼 최근인지 (seq = 지금 사진의 순번)."""
        if time is not None and h[3] is not None:
            return (time - h[3]).total_seconds() <= MEM_DAYS * 86400
        return (self.seq + 1 if seq is None else seq) - h[4] <= MEM_FRAMES

    def _prior(self, time=None):
        """앞 자리 라벨: 개체마다 최근(MEM_DAYS)에 차지했던 자리 전부, 그 위에 가장 최근 자리 (다른 개체의 옛 자리보다 우선)."""
        pr = np.zeros(self.shape, np.int32)
        H, W = self.shape
        ox, oy = int(round(self.off[0])), int(round(self.off[1]))

        def paste(c, y0, x0, k):
            y0, x0 = y0 + oy, x0 + ox
            a0, b0 = max(y0, 0), max(x0, 0)
            a1, b1 = min(y0 + c.shape[0], H), min(x0 + c.shape[1], W)
            if a1 > a0 and b1 > b0:
                pr[a0:a1, b0:b1][c[a0 - y0:a1 - y0, b0 - x0:b1 - x0]] = k

        order = sorted(self.objs.items(), key=lambda t: t[1]["seq"])
        for k, o in order:
            for h in o["hist"][:-1]:
                if self._recent(h, time):
                    paste(h[0], h[1], h[2], k)
        for k, o in order:
            paste(o["crop"], o["y0"], o["x0"], k)
        return pr

    def _resize(self, shape):
        """사진 크기가 바뀌면 지금까지의 자리를 새 크기로 옮긴다."""
        pr = cv2.resize(self._prior().astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        sx, sy = shape[1] / self.shape[1], shape[0] / self.shape[0]
        ox, oy = self.off                                    # 화분 원·개체 중심도 새 크기의 (이동 0인) 좌표로
        self.pot_votes = [((x + ox) * sx, (y + oy) * sy, r * sx) for x, y, r in self.pot_votes]
        self.where = {k: [((x + ox) * sx, (y + oy) * sy, a) for x, y, a in w] for k, w in self.where.items()}
        meta = dict(self.objs)
        self.objs = {}
        self.shape, self.off, self.prev = shape, np.zeros(2), None
        self._store(pr.astype(np.int32), None, None, meta=meta)

    def _store(self, lab, hue, time, meta=None):
        keep_meta = meta is not None
        if not keep_meta:
            self.seq += 1
        ox, oy = int(round(self.off[0])), int(round(self.off[1]))
        h = _label_median(lab, hue, int(lab.max()) + 1) if hue is not None else None
        for k, bx in _boxes(lab, pad=0).items():
            old = (meta or self.objs).get(k, {})
            o = {"crop": lab[bx] == k, "y0": bx[0].start - oy, "x0": bx[1].start - ox,
                 "hue": old.get("hue", np.nan) if h is None or not np.isfinite(h[k]) else float(h[k]),
                 "time": old.get("time") if keep_meta else time,
                 "seq": old.get("seq", self.seq) if keep_meta else self.seq,
                 "born": old.get("born", self.seq)}
            now = (o["crop"], o["y0"], o["x0"], o["time"], o["seq"])
            o["hist"] = [now] if keep_meta else \
                [m for m in old.get("hist", []) if self._recent(m, time, self.seq)] + [now]
            self.objs[k] = o

    def _merge_new(self, lab, hue, ppc):
        """첫 사진에 없던 개체끼리 맞닿고 색이 맞으면(또는 한쪽이 작은 점이면) 번호가 작은 쪽으로 합친다."""
        pairs = _touching(lab, self.n_first)
        if not pairs:
            return lab
        top = int(lab.max()) + 1
        area = np.bincount(lab.ravel(), minlength=top)
        h = _label_median(lab, hue, top)
        parent = np.arange(top)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in sorted(pairs):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            small = min(area[a], area[b]) < BIG_CM2 * ppc ** 2
            if small or (_compat(h[a], h[b]) and _compat(h[b], h[a])):
                parent[max(ra, rb)] = min(ra, rb)
        lut = np.array([find(i) for i in range(top)], np.int32)
        for k in np.flatnonzero(lut != np.arange(top)):
            self.objs.pop(int(k), None)
            self.names.pop(int(k), None)
        return lut[lab]

    def _expire(self, lab, time):
        """첫 사진에 없던 개체가 오래 안 보이면 잊는다."""
        seen = set(np.unique(lab).tolist())
        for k in [k for k in self.objs if k > self.n_first and k not in seen]:
            o = self.objs[k]
            old = (time - o["time"]).total_seconds() > EXPIRE_DAYS * 86400 if time is not None and o["time"] is not None \
                else self.seq - o["seq"] >= EXPIRE_FRAMES
            if old:
                del self.objs[k]

    def assign(self, mask, rgb01, lin, ppc, time=None, unknown=None, min_px=0):
        """mask: 잎 마스크(bool), rgb01: 보정 sRGB, lin: 선형 RGB, unknown: 색을 모르는 픽셀(포화).
        → (라벨 int32: 0 = 식물 아님, 1… = 개체 번호, {번호: 이름} — 표에 넣을 개체만)."""
        mask = np.asarray(mask, bool)
        hue = pixel_hue(lin, mask, unknown, ppc)
        g = _small_gray(rgb01)
        first = self.shape is None
        if first:
            lab, cnt = group_pieces(mask, hue, ppc)
            self.next = cnt + 1
            self.n_first = cnt
            self.shape = mask.shape
        else:
            if mask.shape != self.shape:
                self._resize(mask.shape)
            self.shift = estimate_shift(self.prev, g)
            self.off = self.off + np.array(self.shift) * SHIFT_K
            prior = self._prior(time)
            grow, obj_hue = {}, {}
            for k, o in self.objs.items():
                days = NO_TIME_DAYS if time is None or o["time"] is None else \
                    max((time - o["time"]).total_seconds(), 0) / 86400
                grow[k] = (GROW_CM + GROW_DAY_CM * days) * ppc
                obj_hue[k] = o["hue"]
            lab, self.next = split(mask, prior, hue, ppc, grow, obj_hue, self.next)
            lab = self._merge_new(lab, hue, ppc)
        owners = self._pot_owners()
        lab = self._absorb(lab, owners, hue, None if first else prior)
        lab = _drop_specks(lab, ppc)
        lab = self._trim_outside(lab, ppc, owners)
        self._store(lab, hue, time)
        if not first:
            self._expire(lab, time)
        self._pot_evidence(lab, rgb01, ppc)
        self.prev = g
        self.last = lab
        return lab, self._name(lab, hue, min_px, first, ppc)

    def _pot_evidence(self, lab, rgb01, ppc):
        """이번 사진에서 개체마다 중심 자리와, 찾히면 화분 원을 적어 둔다 (pot_names에서 모아 씀)."""
        self.n_frames += 1
        tray = tray_pixels(rgb01, lab > 0, ppc)
        ox, oy = self.off
        area = np.bincount(lab.ravel())
        for k, bx in _boxes(lab, pad=0).items():
            if area[k] < POT_MIN_CM2 * ppc ** 2:
                continue
            ys, xs = np.nonzero(lab[bx] == k)
            c = (xs.mean() + bx[1].start, ys.mean() + bx[0].start)
            self.where.setdefault(k, []).append((c[0] - ox, c[1] - oy, area[k] / ppc ** 2))
            circ = pot_circle(tray, c, ppc)
            if circ is not None:
                self.pot_votes.append((circ[0] - ox, circ[1] - oy, circ[2]))

    def _pot_owners(self):
        """지금까지 찾은 화분(2장 이상)마다 그 화분의 식물: 처음 본 중심이 화분 안(POT_SAME)인 개체 중 가장 큰 것
        (넓이 합). → {개체 번호: (x, y, r) 화분 원, 지금 사진 좌표}"""
        if len(self.pot_votes) < 2 or not self.where:
            return {}
        pots = self.pots(need=2)
        best = {}
        for k, w in self.where.items():
            if k not in self.objs:
                continue
            x0, y0 = w[0][0], w[0][1]
            score = sum(a for _, _, a in w)
            for j, (px, py, r, _) in enumerate(pots):
                if np.hypot(x0 - px, y0 - py) <= POT_SAME * r:
                    if j not in best or score > best[j][1]:
                        best[j] = (k, score)
                    break
        ox, oy = self.off
        return {k: (pots[j][0] + ox, pots[j][1] + oy, pots[j][2]) for j, (k, _) in best.items()}

    def _absorb(self, lab, owners, hue=None, prior=None):
        """화분 식물의 화분 안에 중심이 있고 그 식물에 닿은 다른 개체(화분 식물이 아닌 것)는 그 식물로 합친다 (한 화분에 한 식물).
        해가 낮을 때 색·그늘 때문에 잎 일부가 떨어져 새 개체가 되면, 다음 사진부터 그 개체가 앞 자리를 지키며 잎을 나눠
        가졌다 (TG-7 2차 11/10 15시 P6에서 떨어진 10 cm² → 11/22에는 P6 잎 40 cm²를 가짐). 옆 화분 식물은 합치지 않는다.
        hue를 주면 색상각이 그 식물과 맞는 개체만 합친다 (화분 흙 위 이끼는 따로 둔다). 다만 절반 넘게 그 식물의 앞 자리
        (prior)였던 개체는 색과 상관없이 합친다 — 해가 낮을 때 색이 잠깐 달라져 떨어져 나간 그 식물의 잎이다."""
        if not owners:
            return lab
        H, W = lab.shape
        boxes = _boxes(lab, pad=0)
        one = np.ones((3, 3), np.uint8)
        out = lab
        for k, (px, py, r) in owners.items():
            if k not in boxes:
                continue
            y0, y1 = max(int(py - r) - 1, 0), min(int(py + r) + 2, H)
            x0, x1 = max(int(px - r) - 1, 0), min(int(px + r) + 2, W)
            if y1 <= y0 or x1 <= x0:
                continue
            sub = out[y0:y1, x0:x1]
            inside = (np.arange(x0, x1)[None, :] - px) ** 2 + (np.arange(y0, y1)[:, None] - py) ** 2 <= r * r
            cand = [int(j) for j in np.unique(sub[inside]) if j and j != k and j not in owners and j in boxes]
            if not cand:
                continue
            near_k = cv2.dilate((sub == k).astype(np.uint8), one) > 0
            for j in cand:
                bj = boxes[j]
                ys, xs = np.nonzero(lab[bj] == j)
                if (xs.mean() + bj[1].start - px) ** 2 + (ys.mean() + bj[0].start - py) ** 2 > r * r:
                    continue                                     # 중심이 화분 밖 (트레이 밖 모종·매트)
                if not (near_k & (sub == j)).any():
                    continue                                     # 안 닿음 (빈 곳의 이끼)
                was_k = prior is not None and (prior[bj][lab[bj] == j] == k).mean() >= 0.5
                if hue is not None and ABSORB_HUE and not was_k:
                    vj = hue[bj][lab[bj] == j]
                    vj = vj[np.isfinite(vj)]
                    hj = float(np.median(vj)) if vj.size else np.nan
                    hk = self.objs.get(k, {}).get("hue", np.nan)
                    if np.isfinite(hj) and np.isfinite(hk) and not (_compat(hj, hk) and _compat(hk, hj)):
                        continue                                 # 색이 다름 (이끼)
                if out is lab:
                    out = lab.copy()
                    sub = out[y0:y1, x0:x1]
                out[bj][out[bj] == j] = k
                for d in (self.objs, self.names, self.where):
                    d.pop(j, None)
        return out

    def _trim_outside(self, lab, ppc, owners=None):
        """화분 식물은 화분 밖의 가는 이음 너머를 뺀다 (_trim_thin)."""
        owners = self._pot_owners() if owners is None else owners
        return _trim_thin(lab, owners, ppc) if owners else lab

    def pots(self, need=None):
        """화분 = 여러 사진에서 같은 자리(POT_SAME)에 거듭 찾은 원. POT_VOTES 비율 이상의 사진(최소 2장)에서 나온 것만
        (need를 주면 그 표 수 이상). → [(x, y, r, 표 수)] 첫 사진 좌표."""
        if not self.pot_votes:
            return []
        V = np.asarray(self.pot_votes, float)
        need = max(2.0, POT_VOTES * self.n_frames) if need is None else need
        tol = POT_SAME * float(np.median(V[:, 2]))
        out, left = [], np.ones(len(V), bool)
        while left.any():
            idx = np.flatnonzero(left)
            P = V[idx]
            near = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) <= tol
            i = int(near.sum(1).argmax())
            if near[i].sum() < need:
                break
            x, y, r = np.median(P[near[i]], 0)
            out.append((float(x), float(y), float(r), int(near[i].sum())))
            left[idx[near[i]]] = False
        return out

    def pot_names(self):
        """화분 안 식물만 표에: 화분마다 중심이 그 안(POT_SAME × 반지름)에 있는 이름 붙은 개체 중 가장 큰 것
        (넓이 × 보인 사진 수) 하나. 번호는 화분 순서(위→아래 줄, 왼→오른쪽)로 P1, P2 …
        → ({개체 번호: 새 이름}, [(x, y, r) 그 화분들 — 첫 사진 좌표, 이름 순서]). 화분을 못 찾으면 (None, [])."""
        pots = self.pots()
        best = {}
        for k, w in self.where.items():
            if k not in self.names:
                continue
            w = np.asarray(w, float)
            x, y, score = np.median(w[:, 0]), np.median(w[:, 1]), w[:, 2].sum()
            for j, (px, py, r, _) in enumerate(pots):
                if np.hypot(x - px, y - py) <= POT_SAME * r and (j not in best or score > best[j][1]):
                    best[j] = (k, score)
        if not best:
            return None, []
        js = sorted(best)
        r_med = float(np.median([pots[j][2] for j in js]))
        order = [js[i] for i in _rows([pots[j][:2] for j in js], r_med)]
        names = {best[j][0]: f"P{n}" for n, j in enumerate(order, 1)}
        return names, [pots[j][:3] for j in order]

    def _name(self, lab, hue, min_px, first, ppc):
        area = np.bincount(lab.ravel())
        big = [int(k) for k in np.flatnonzero(area) if k > 0 and area[k] >= max(min_px, 1)]
        if first:
            H, W = lab.shape
            pos = {}
            for k, bx in _boxes(lab, pad=0).items():
                if k in big:
                    ys, xs = np.nonzero(lab[bx] == k)
                    pos[k] = (round((ys.mean() + bx[0].start) / H * 3), (xs.mean() + bx[1].start) / W)
            for k in sorted(big, key=lambda k: pos[k]):
                self.n_named += 1
                self.names[k] = f"P{self.n_named}"
            hv = hue[np.isin(lab, big)] if big else np.empty(0)
            hv = hv[np.isfinite(hv)]
            self.ref_hue = float(np.median(hv)) if hv.size else np.nan
        else:
            edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
            new = [k for k in big if k not in self.names and k not in edge and area[k] >= NEW_MIN_CM2 * ppc ** 2
                   and self.objs[k]["born"] < self.seq]
            if new:                              # 첫 사진에 없던(작던) 덩어리: 안쪽·크고·식물 색이고 앞 사진에도 있었을 때부터
                h = _label_median(lab, hue, area.size)
                for k in new:
                    if not np.isfinite(self.ref_hue) or abs(h[k] - self.ref_hue) <= NEW_HUE:
                        self.n_named += 1
                        self.names[k] = f"P{self.n_named}*"
        return {k: self.names[k] for k in big if k in self.names}

    def snapshot(self):
        """마지막 사진의 개체 라벨과 이름 → 저장 그림에서 같은 나눔을 쓰도록 (PNG 압축)."""
        if self.last is None:
            return None
        ok, buf = cv2.imencode(".png", self.last.astype(np.uint16))
        return buf.tobytes(), {int(k): v for k, v in self.names.items()}


def load_snapshot(snap):
    """snapshot() → (라벨 int32, {번호: 이름})."""
    data, names = snap
    lab = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.int32)
    return lab, names


def split_like(mask, lin, ppc, unknown, prior_lab, prior_names, min_px=0):
    """같은 사진을 다른 크기로 다시 나눌 때(저장 그림): 분석 때 나눈 라벨을 이 크기로 늘려 앞 자리로 쓴다.
    → (라벨, {번호: 이름}) — 분석 때 이름이 있던 개체만. 분석 때 없던 덩어리는 이름 없이 새 번호."""
    mask = np.asarray(mask, bool)
    pr = cv2.resize(prior_lab.astype(np.float32), (mask.shape[1], mask.shape[0]),
                    interpolation=cv2.INTER_NEAREST).astype(np.int32)
    hue = pixel_hue(lin, mask, unknown, ppc)
    K = int(pr.max())
    oh = _label_median(np.where(mask, pr, 0), hue, K + 1)
    grow = {k: EXPORT_GROW_CM * ppc for k in range(1, K + 1)}
    lab, _ = split(mask, pr, hue, ppc, grow, {k: oh[k] for k in range(1, K + 1)}, K + 1)
    lab = _drop_specks(lab, ppc)
    area = np.bincount(lab.ravel(), minlength=K + 1)
    return lab, {int(k): v for k, v in prior_names.items() if k <= K and area[k] >= max(min_px, 1)}
