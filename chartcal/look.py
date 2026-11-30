"""식물 색 맞춤 (저장 그림용): 햇빛·반사·그늘 때문에 사진마다 달라 보이는 식물을, 같은 날 빛이 고르게 퍼진 사진의
같은 식물 색에 맞춰 일관되게 보이게 한다. 색 지표(CSV)는 바꾸지 않는다 — 지표는 센서가 직접 잰 값이다.

왜 필요한가: 차트 보정은 차트가 받은 빛의 색·세기를 없앤다. 그런데 직사광에서는 식물이 차트와 다르게 빛을 받는다.
해를 향한 잎은 더 밝고 번들거리고(정반사·잎 표면 세포의 반짝임), 그늘진 포기는 하늘빛만 받는다. 차트 한 장으로는
이 차이를 지울 수 없다 (TG-7 11/05: 같은 포기가 10시 L* 41–46, 12시 47–54로 밝고 노랗게).
같은 날 몇 시간 사이에는 식물 색이 거의 변하지 않으므로, 그날 빛이 고른 사진의 식물을 기준으로 다른 사진의 같은
식물을 맞춘다. 기준은 식물마다 고른다: 같은 날, 차트 경고가 없는 사진 중 그 식물의 포화(반사) 비율이 REF_GLARE 이하인
사진 (바닥 매트·옆 트레이 같은 다른 초록 덩어리에 끌려가지 않게). 날짜마다 따로 맞추므로 날이 바뀌며 생기는 변화는 남는다.

방법 (식물마다, Lab D50):
  1. 굵은 성분(LF: 식물 안에서만 LF_CM로 흐린 값)과 잔결(HF = 나머지: 잎맥·가장자리·표면 결)로 나눈다.
     굵은 성분은 다시 큰 명암(VLF: VLF_CM로 흐린 값, 잎·포기 단위)과 중간 무늬(MF = LF − VLF: 0.3–0.8 cm, 해 든 자리·
     다른 잎이 드리운 그림자·되살린 반사 얼룩)로 나눈다.
  2. 큰 명암의 분포(평균·공분산)를 기준 식물의 분포로 옮기는 선형 변환(Monge–Kantorovich, Pitié & Kokaram 2007)을
     적용한다: 해 든 쪽은 어둡고 덜 노랗게, 그늘진 쪽은 밝게 → 고르게 비친 모습. 변환이 매끈해 경계선이 안 생긴다.
     중간 무늬는 채널마다 (기준 세기 ÷ 이 사진 세기)²배로 줄인다 (_mf_scale, Wiener). 분포만 맞추면 잎 위 해 든 자리·
     그림자·되살린 반사가 절반쯤 남아 경계선 같은 얼룩으로 보였다 (TG-7, 사용자 표시).
     분포의 중심·퍼짐은 굵은 밝기 가운데 80%(TRIM) 픽셀로 잰다. 기준 사진의 아주 어두운 꼬리(잎이 겹친 포기 한가운데)와
     햇빛 사진의 깊은 그늘이 평균·퍼짐을 끌어 식물 전체가 어두워지거나 그늘이 덜 펴지지 않게 (TG-7 11/03 14시 윗줄
     가운데 포기: 평균·공분산으로 맞추면 굵은 밝기 중앙 41.4, 가운데 80%로 맞추면 42.4, 기준 43.5).
     맞춘 뒤에도 목표 분포에서 멀리 떨어진 색(잎이 다른 잎에 드리운 깊은 그늘, 강한 반사)은 SOFT_R·SOFT_K로 더 당긴다
     (soften). 선형 변환은 분포 전체를 함께 줄이므로 한쪽에 몰린 깊은 그늘이 다른 잎보다 어둡게 남기 때문.
  3. 잔결은 세기만 기준 식물에 맞춰(줄이기만, HF_MIN까지) 더하고, 밝은 점(반짝임)은 HF_CAP으로 누른다.
     직사광에서는 잎 표면의 작은 굴곡·세포 그늘이 도드라져 잔결이 흐린 빛보다 세다.
  4. 바꾸는 양은 픽셀마다 '잎인 정도'(leaf_weight·_leaf_lf)만큼, 빛의 양 배율(채널별 곱)로 준다. 식물 라벨에 든 흙 틈·
     잎에 닿은 펄라이트·떨어진 이끼 조각(main_body)은 그대로 두고, 잎·흙이 섞인 가장자리는 섞인 만큼만 바꾼다. 예전처럼
     라벨 전체를 잎 색으로 다시 그리면 흰 돌·갈색 흙이 연두색이 되어 '경계선 같은 얼룩'이 생겼다 (TG-7 11/03–05, 사용자 지적).
식물 영역에는 '너무 어두워 식물 판정(plant.MIN_G)에서 빠진 그늘진 잎'도 넣는다 (with_shaded_tips). 빠지면 잎 나머지만
밝아져 끝이 혼자 어둡게 남는다 (11/03 14시 위·아래로 선 어린 잎). 잎인지는 기준 사진에서 그 식물의 잎이 있던
자리(SUPPORT_CM 여유)로 판단한다 — 잎을 거쳐 온 빛으로 초록빛이 도는 그늘진 흙·트레이 아래 초록 매트는 색이 잎 끝과 겹쳐
색만으로는 못 가른다 (그래도 그 식물 잎만큼 초록이고 어두운 픽셀만: TIP_EXG, TIP_S; 다른 날 기준이면 TIP_EXG_NEAR).
그날 기준 사진이 없는 식물(그날 사진이 모두 햇빛이거나 한 장뿐)은 NEAR_HOURS 안에서 시간이 가장 가까운 다른 날의 기준
사진 NEAR_REFS장에 맞춘다 (TG-7 11/02 16시: 그날 사진 한 장, 트레이 6포기 모두 포화 18–57% → 16시간 뒤 11/03 8시에 맞춤;
맞추지 않으면 해 든 얼룩·잔결이 그대로 남았다). 몇 시간 차이에는 식물 색이 거의 그대로라는 같은 가정이다.
그래도 없으면 중심은 그대로 두고 큰 명암의 퍼짐만 SELF_L_STD로, 중간 무늬는 MF_SELF 세기로 줄인다.
"""
import cv2
import numpy as np

from .color import lab_d50_to_linear_srgb, linear_srgb_to_lab_d50

LF_CM = 0.3          # 굵은 성분 크기 (cm). 잎 하나 안의 해·그늘 차이, 되살린 얼룩은 이보다 큼
VLF_CM = 0.8         # 굵은 성분을 한 번 더 나누는 크기 (cm). 이보다 큰 명암(잎·포기 단위: 안쪽 잎이 밝고 겹친 곳이 어두움)은
                     # 분포를 기준에 맞추고(MK), 0.3–0.8 cm 무늬(중간 무늬: 해 든 자리, 다른 잎이 드리운 그림자, 되살린 반사
                     # 얼룩)는 세기를 따로 줄인다. 분포만 맞추면 이 무늬가 절반쯤 남아 잎 위 얼룩·경계선으로 보였다 (TG-7
                     # 사용자 표시 36곳: 둘레 잎과 L* 차이가 차트만 2.5–23, 맞춘 뒤에도 1–10)
MF_FINE_CM = 0.1     # 중간 무늬의 작은 쪽 크기 (cm): 0.1–0.8 cm 무늬를 줄인다. 굵은 성분(LF_CM)으로만 나누면 지름 0.6 cm
                     # 이하 얼룩은 대비의 절반 넘게 잔결 쪽에 들어가 거의 안 줄었다
MF_EDGE_CM = 0.05    # 잎 가장자리에서 이만큼 안쪽부터 중간 무늬를 줄임 — 가장자리의 자연스러운 어두운 테(1–2 px)는 남김.
                     # 0.1 cm로 넓히면 그늘진 잎은 펴지 않은 가장자리가 두꺼운 어두운 테로 남았다 (TG-7 11/04 14시)
GUIDE_EPS = 25.0     # 중간 무늬의 작은 쪽은 밝기 경계를 살려 흐림 (가이드 필터 ε, (L*)²): 둘레 밝기 표준편차가 5보다 작은 잔결은
                     # 흐리고, 해 든 자리·다른 잎 그림자·되살린 반사 테두리(L* 10–20 차이)는 날카로운 채로 중간 무늬에 넣는다.
                     # 그냥 흐리면 이 테두리가 잔결에 남아 펴진 얼룩 자리에 경계선이 그대로 보였다
MF_MIN = 0.1         # 중간 무늬를 줄이는 하한
MF_LOCAL_CM = 0.2    # 군데군데 센 무늬(되살린 반사 원판, 다른 잎 그림자)는 이 크기 둘레의 무늬 세기로 따로 줄인다 —
MF_C = 1.5           # 둘레 세기가 기준 세기의 MF_C배를 넘는 곳만 그 배까지로. 얼룩이 잎 일부에만 있으면 잎 전체로 잰 세기는
                     # 기준과 비슷해(강건 표준편차) 전체 배율로는 안 줄어든다. 둘레 세기는 부드러워 얼룩 테두리에 고리가 안 생김
MF_SELF = (1.2, 0.6, 1.2)  # 기준 사진이 없을 때 중간 무늬 목표 세기 (L*, a*, b*): TG-7 흐린 빛 사진 식물의 중앙값
HF_CAP = 6.0         # 잔결 상한 (L*, a*, b* 단위): 이보다 튀는 밝은 점(반짝임)은 누름
HF_MIN = 0.3         # 잔결 세기를 기준 식물에 맞출 때 줄이는 한계 (직사광은 잎 표면 굴곡·세포를 도드라지게 해
                     # 0.05–0.3 cm 무늬가 흐린 빛의 2–2.5배: TG-7 11/04 14시 3.3–5.1, 같은 포기 10시 1.5–2.4)
REF_GLARE = 0.1      # 기준: 그 식물의 포화(반사) 비율이 이 이하 (TG-7 흐린 빛 사진 0–0.1, 햇빛 0.1–0.75)
SELF_L_STD = 2.5     # 기준 사진이 없을 때 큰 명암(VLF L*) 표준편차 상한 (TG-7 흐린 빛 사진 식물 중앙값 0.9–1.0,
                     # 햇빛 1.7–2.4: 가운데 80%로 잰 값)
NEAR = 0.05          # 같은 날 같은 식물: 중심이 사진 폭·높이의 이 비율 안
SAME_ID_NEAR = 0.15  # 이름이 같으면(번호를 이은 시계열) 중심이 이 안이면 같은 식물 (카메라 이동 TG-7 11/05 12시 0.04)
MIN_PX = 200         # 이보다 작은 덩어리는 맞추지 않음
TRIM = (10, 90)      # 분포의 중심·퍼짐은 굵은 밝기 이 백분위 사이 픽셀로 잼
SOFT_R = 2.0         # 맞춘 뒤에도 목표 분포에서 (마할라노비스 거리로) 이보다 먼 색(깊은 그늘·강한 반사)은
SOFT_K = 0.3         # 넘는 만큼을 이 배로 줄여 목표 쪽으로 더 당김. 보통 범위의 명암은 그대로
TIP_CM2 = 0.02       # 식물 안 이보다 작은 구멍(초록 판정에서 빠진 어두운 1–2 px)은 메움
HOLE_CM2 = 0.08      # 이보다 작고 초록빛인 식물 안 구멍은 잎(위 잎이 드리운 그늘)으로 메움
TIP_EXG = 0.6        # 그늘진 잎 끝으로 더할 픽셀의 최소 초록 정도: 그 식물 잎 ExG 중앙값의 이 배 (흐려서)
TIP_S = 0.1          # 그늘진 잎 끝으로 더할 최소 밝기 R+G+B (sRGB, σ 1 px로 흐려서). TG-7 11/04 14시 그늘진 잎 0.3–0.4,
                     # 그 둘레 그늘진 흙 0.15 (초록 정도가 잡음으로 0.2–0.5까지 튀어 잎 끝으로 들어가 밝은 점이 됐다)
TIP_EXG_NEAR = 0.8   # 그날 기준이 없어 다른 날 기준 사진의 잎 자리로 그늘진 잎 끝을 찾을 때는 더 초록인 픽셀만 (잎 ExG 중앙값의
                     # 이 배). TG-7 11/02 16시 그늘진 잎 끝 0.24–0.31 (잎 중앙값 0.23), 잎 그늘의 초록빛 흙 0.1–0.16.
                     # 잎 자리 없이 색으로만 이어 붙이면 트레이 아래 초록 매트(잎만큼 초록이고 어두움)까지 6 cm² 들어가 검게 탔다
HOLE2_CM2 = 0.15     # 이보다 작은 식물 안 구멍은 더 초록이면(ExG > 1.5·thr) 메움: 잎 위 반사가 포화로 빠진 구멍 (11/02 16시 0.08 cm²)
TIP_MAX_FRAC = 0.5   # 그늘진 잎 끝으로 더할 넓이가 그 식물 넓이의 이 배를 넘으면 잎 끝이 아님 (트레이 밖 초록 바닥 매트가 식물로
                     # 잡힌 것: TG-7 11/03 12·14시 4–5만 px가 더해져 매트가 직선 테두리로 밝아졌다). 진짜 잎 끝은 0.05–0.38배
PIECE_CM2 = 0.5      # 식물 몸(가장 큰 덩어리)에서 떨어진 조각은 이 이상이고 몸의 PIECE_FRAC 이상일 때만 맞춤.
PIECE_FRAC = 0.1     # 그보다 작은 조각은 이끼·초록빛 흙이라 잎 색으로 칠하면 흙 위 연두 얼룩이 됨 (TG-7 11/04 14시: 0.06–0.36 cm²)
SUPPORT_CM = 0.03    # 기준 사진의 잎 자리를 이만큼만 넓혀 씀. 0.1 cm로 넓히면 잎 밑동 둘레 초록빛 흙·잎에 닿은 펄라이트까지
                     # 잎 색으로 바뀌어 잎이 흙으로 번진 듯한 들쭉날쭉한 경계선이 생겼다
ALIGN_CM = 0.5       # 기준 잎 자리를 이 사진 식물에 맞출 때 찾는 범위 (±)
EDGE_PX = 2          # 식물 라벨 바깥 이 픽셀 안도 잎인 만큼 맞춤 (잎·흙이 섞인 가장자리, 열림 연산에 빠진 가는 잎 끝)
EDGE_CM = 0.04       # 잔결 줄이기·밝은 점 누르기는 잎 가장자리에서 이만큼 안쪽부터 — 가장자리의 자연스러운 어두운 테가
                     # 남아야 잎이 오려 붙인 스티커처럼 보이지 않는다
DARK_S = (0.05, 0.15)  # R+G+B(sRGB)가 이 사이면 잎인 정도를 줄임: 아주 어두운 픽셀은 초록 정도(ExG)가 잡음
GAIN = (0.2, 5.0)    # 픽셀에 곱하는 빛 배율 범위
DIM = (0.35, 0.65)   # 라벨 밖 테두리 픽셀의 밝기 ÷ 둘레 잎 밝기(휘도): 이 사이에서 잎인 정도 0→1 (어두운 흙 알갱이는 0)
ENC = (0.45, 0.7)    # 라벨 안 확실하지 않은 픽셀: 둘레(σ ENC_CM)에서 확실한 잎이 차지한 비율이 이 사이면 잎인 정도 0→1
ENC_CM = 0.08        # (잎이 겹친 틈은 폭 0.1–0.15 cm라 둘레가 거의 잎, 바깥 흙과 이어진 틈·가장자리 펄라이트는 절반 이하)
NEAR_HOURS = 24.0    # 그날 기준이 없을 때 이 시간 안의 다른 날 기준 사진을 씀 (가까운 순)
NEAR_REFS = 2        # 그때 쓸 기준 사진 수


def _box(mask, pad):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (slice(max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)),
            slice(max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)))


def _lab(lin):
    lin = np.clip(np.asarray(lin, np.float64), 0, None)
    return linear_srgb_to_lab_d50(lin.reshape(-1, 3)).reshape(lin.shape)


def coarse(lab, mask, sig):
    """식물 안 픽셀끼리만 흐린 굵은 성분 (흙·트레이 색이 섞이지 않게 정규화 합성곱)."""
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur((lab * m[..., None]).astype(np.float32), (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)[..., None]
    return num / np.maximum(den, 1e-6)


def leaf_record(mask, shape):
    """식물 하나의 잎 자리 (기준 사진에서 잎 끝까지 쓸 때 씀): 정규화 상자 + 압축한 잘라낸 마스크."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = shape[:2]
    crop = np.asarray(mask[y0:y1, x0:x1], bool)
    return {"box": (x0 / w, y0 / h, x1 / w, y1 / h), "bits": np.packbits(crop), "shape": crop.shape}


def _best_place(big, target, x0, y0, R):
    """기준 잎 자리(big)를 이 사진 식물 마스크(target)와 가장 많이 겹치는 자리로: (x0, y0) 둘레 ±R 안, 같으면 가까운 쪽."""
    h, w = target.shape
    th, tw = big.shape
    pad = np.zeros((th + 2 * R, tw + 2 * R), np.float32)
    ys, xs = y0 - R, x0 - R
    sy0, sx0, sy1, sx1 = max(ys, 0), max(xs, 0), min(ys + th + 2 * R, h), min(xs + tw + 2 * R, w)
    if sy1 <= sy0 or sx1 <= sx0:
        return x0, y0
    pad[sy0 - ys:sy1 - ys, sx0 - xs:sx1 - xs] = target[sy0:sy1, sx0:sx1]
    res = cv2.matchTemplate(pad, big.astype(np.float32), cv2.TM_CCORR)       # 겹치는 픽셀 수
    if res.max() <= 0:
        return x0, y0
    yy, xx = np.mgrid[:res.shape[0], :res.shape[1]]
    dy, dx = np.unravel_index(np.argmax(res - 1e-3 * np.hypot(yy - R, xx - R)), res.shape)
    return x0 - R + int(dx), y0 - R + int(dy)


def support_labels(plants, labels, ppc, key="look_support"):
    """plants[i][key](기준 사진의 같은 식물 잎 자리: look_support = 같은 날, look_tip_support = 맞춤에 쓴 기준 전부)를
    이 사진에 그린 라벨 그림.
    기준 잎 자리는 이 사진의 식물(labels)과 가장 많이 겹치는 자리로 맞춘다 — 중심으로 맞추면 잎 끝이 빠진 식물은 중심이
    치우쳐 잎 자리도 밀린다. 몇 시간 사이 잎이 조금 움직여도 들어오게 SUPPORT_CM만큼 넓힌다."""
    h, w = labels.shape[:2]
    out = np.zeros((h, w), np.int32)
    r = max(1, int(round(SUPPORT_CM * float(ppc))))
    R = max(2, int(round(ALIGN_CM * float(ppc))))                            # 맞출 때 찾는 범위
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for p in plants:
        m = np.zeros((h, w), np.uint8)
        target = (labels == p["label"]).astype(np.float32)
        for rec, (qx, qy) in p.get(key, []):
            crop = np.unpackbits(rec["bits"])[:rec["shape"][0] * rec["shape"][1]].reshape(rec["shape"])
            dx, dy = (p["cx"] - qx) * w, (p["cy"] - qy) * h
            x0, y0, x1, y1 = (int(round(v)) for v in (rec["box"][0] * w + dx, rec["box"][1] * h + dy,
                                                       rec["box"][2] * w + dx, rec["box"][3] * h + dy))
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            big = cv2.resize(crop.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            x0, y0 = _best_place(big, target, x0, y0, R)
            x1, y1 = x0 + big.shape[1], y0 + big.shape[0]
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if cx1 > cx0 and cy1 > cy0:
                m[cy0:cy1, cx0:cx1] |= big[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        if m.any():
            out[(cv2.dilate(m, k) > 0) & (out == 0)] = p["label"]
    return out


def with_shaded_tips(labels, rgb01, ppc, thr=0.08, support=None, near_ids=()):
    """식물 라벨 그림에, 너무 어두워(plant.MIN_G) 식물 판정에서 빠진 그늘진 잎을 그 식물 번호로 더한다:
    그 식물 잎만큼 초록이고 기준 사진의 잎 자리(support: support_labels) 안이며 그 식물에 붙은 픽셀.
    near_ids: 다른 날 기준 사진의 잎 자리를 쓴 식물 번호 — 더 초록인(TIP_EXG_NEAR) 픽셀만.
    더할 넓이가 식물 넓이의 TIP_MAX_FRAC배를 넘는 식물은 안 더한다 (식물로 잡힌 바닥 매트).
    식물 안의 구멍은 메운다: TIP_CM2 미만(초록 판정에서 빠진 어두운 1–2 px)은 모두, HOLE_CM2 미만은 초록빛이면(위 잎이
    드리운 그늘 — 안 메우면 밝힌 잎 위에 어두운 점으로 남음; 잎 사이로 보이는 갈색 흙은 그대로), HOLE2_CM2 미만은 더
    초록이면(잎 위 반사가 포화로 빠진 구멍). 식물 몸에서 떨어진 작은 조각(main_body)은 뺀다."""
    labels = np.asarray(labels, np.int32)
    if not np.isfinite(ppc) or ppc <= 0 or not labels.any():
        return labels
    from .plant import MIN_G
    small = TIP_CM2 * ppc ** 2
    rgb = cv2.GaussianBlur(np.asarray(rgb01, np.float32), (0, 0), 1.0)   # 어두운 흙의 초록 정도는 픽셀 잡음이라 살짝 흐려서 봄
    s = rgb.sum(-1) + 1e-6
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    raw_g = np.asarray(rgb01, np.float32)[..., 1]
    support = np.zeros(labels.shape, np.int32) if support is None else np.asarray(support, np.int32)
    n_lab = int(max(labels.max(), support.max())) + 1
    med = np.zeros(n_lab, np.float32)                  # 식물마다 잎 ExG 중앙값
    for lab in np.unique(labels[labels > 0]):
        med[lab] = float(np.median(exg[labels == lab]))
    # 그늘진 잎 = 식물 판정 하한(MIN_G) 언저리로 어두운 픽셀만: 흐리면 잎 옆 밝은 펄라이트도 초록이 섞여 들어오므로
    dark = (s > TIP_S) & (raw_g < 1.25 * MIN_G) & (labels == 0)
    k3 = np.ones((3, 3), np.uint8)
    if support.any():
        # 그 식물 잎만큼 초록이어야 그늘진 잎 (잎의 TIP_EXG배 이상): 잎이 몇 시간 사이 움직여 기준 잎 자리에 드러난 그늘진
        # 펄라이트·흙도 잎 빛을 받아 초록빛(ExG 0.1–0.16)이 돌지만 그늘진 잎(0.19–0.35)보다 덜하다 (TG-7 11/04 14시)
        lut = np.maximum(thr, TIP_EXG * med)
        ids = np.array([i for i in near_ids if 0 < i < n_lab], int)
        if len(ids):                                   # 다른 날 잎 자리를 쓴 식물은 더 초록이어야
            lut[ids] = np.maximum(thr, TIP_EXG_NEAR * med[ids])
        cand = dark & (exg > lut[support]) & (support > 0)
        n, comp = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        if n > 1:                                      # 그 식물(같은 번호)에 붙은 덩어리만
            near = cv2.dilate(labels.astype(np.float32), k3).astype(np.int32)
            ok = np.zeros(n, bool)
            on = cand & (near > 0) & (near == support)
            ok[np.unique(comp[on])] = True
            ok[0] = False
            add = ok[comp]
            big = np.bincount(support[add], minlength=n_lab) > TIP_MAX_FRAC * np.bincount(labels.ravel(), minlength=n_lab)
            add &= ~big[support]                       # 식물보다 크게 붙는 '잎 끝'은 바닥 매트 같은 다른 초록
            labels = np.where(add, support, labels)
    # 식물 안의 구멍 메우기 (흙과 이어진 바깥은 건드리지 않음)
    n, comp, st, _ = cv2.connectedComponentsWithStats((labels == 0).astype(np.uint8), connectivity=4)
    area = st[:, cv2.CC_STAT_AREA]
    hole = area < small
    mid = np.flatnonzero((area >= small) & (area < HOLE2_CM2 * ppc ** 2))
    if len(mid):
        hm = np.array([np.median(exg[comp == i]) for i in mid])
        need = np.where(area[mid] < HOLE_CM2 * ppc ** 2, thr, 1.5 * thr)
        hole[mid[hm > need]] = True
    hole[0] = False
    if hole.any():
        grown = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        for _ in range(int(np.sqrt(HOLE2_CM2) * ppc) + 1):  # 구멍 가장자리부터 둘레 식물 번호를 퍼뜨려 채움
            fill = hole[comp] & (labels == 0) & (grown > 0)
            if not fill.any():
                break
            labels = np.where(fill, grown, labels)
            grown = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
    return main_body(labels, ppc)


def main_body(labels, ppc):
    """식물마다 가장 큰 덩어리(식물 몸)와, 떨어졌어도 PIECE_CM2 이상이고 몸의 PIECE_FRAC 이상인 조각만 남긴 라벨 그림.
    식물 판정은 0.8 cm 안의 초록을 한 개체로 묶어서, 둘레 흙 위 이끼·초록빛 흙 조각도 그 식물에 들어간다. 이것까지 잎
    색에 맞추면 흙 위에 딱딱한 테두리의 연두 얼룩이 생긴다."""
    out = np.array(labels, np.int32, copy=True)
    if not np.isfinite(ppc) or ppc <= 0:
        return out
    for lab in np.unique(out[out > 0]):
        m = out == lab
        sl = _box(m, 1)
        n, comp, st, _ = cv2.connectedComponentsWithStats(m[sl].astype(np.uint8), connectivity=8)
        if n <= 2:
            continue
        area = st[:, cv2.CC_STAT_AREA].astype(np.float64)
        area[0] = 0
        big = area.max()
        keep = (area == big) | ((area >= PIECE_CM2 * ppc ** 2) & (area >= PIECE_FRAC * big))
        drop = ~keep[comp] & (comp > 0)
        out[sl][drop] = 0
    return out


def leaf_weight(rgb01, labels, ppc, thr=0.08, leaf=None):
    """→ (픽셀마다 잎인 정도 0–1, 픽셀마다 식물 번호 = 라벨 + 바깥 EDGE_PX 테두리, 확실한 잎 픽셀).
    식물 라벨에는 잎 말고도 흙 틈(닫힘 연산)과 잎에 닿은 펄라이트 포화(무채색으로 채움)가 들어 있다. 이것까지 잎 색에 맞추면
    흰 펄라이트·갈색 흙이 연두색이 되어, 잎이 흙으로 번진 듯한 들쭉날쭉한 테두리와 흙 위 연두 얼룩이 생긴다 (TG-7 11/03–04).
    잎인 정도 = 초록 정도 ExG가 thr/2→thr에서 0→1 (갈색 흙 ExG ≈ 0–0.02는 0), 아주 어두운 픽셀(ExG가 잡음)은 줄임.
    leaf(색과 상관없이 잎인 픽셀: 되살린 잎 반사처럼 옅은 색)와 잎에 둘러싸인 작은 구멍(TIP_CM2 미만: 잎 위 어두운 점)은 1.
    라벨 바로 바깥 EDGE_PX 픽셀도 같은 규칙으로 넣는다 — 열림 연산에 빠진 가는 잎 끝·섞인 가장자리도 잎과 같이 바뀐다.
    확실한 잎 = 식물 판정과 같은 잎 픽셀(plant.exg_mask)·leaf·작은 구멍: 밝기로 다시 거르지 않는다 (_leaf_lf)."""
    from .plant import exg_mask
    rgb = np.asarray(rgb01, np.float32)
    s = rgb.sum(-1)
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / (s + 1e-6)
    w = np.clip(2 * exg / thr - 1, 0, 1) * np.clip((s - DARK_S[0]) / (DARK_S[1] - DARK_S[0]), 0, 1)
    labels = np.asarray(labels, np.int32)
    k = np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)
    owner = np.where(labels > 0, labels, cv2.dilate(labels.astype(np.float32), k).astype(np.int32))
    sure = np.zeros(labels.shape, bool) if leaf is None else np.asarray(leaf, bool) & (labels > 0)
    hard = ((w >= 0.5) | sure) & (owner > 0)
    n, comp, st, _ = cv2.connectedComponentsWithStats((~hard).astype(np.uint8), connectivity=4)
    if n > 1 and np.isfinite(ppc) and ppc > 0:
        hole = st[:, cv2.CC_STAT_AREA] < TIP_CM2 * ppc ** 2
        hole[0] = False
        sure |= hole[comp] & (owner > 0)
    w = np.where(sure, 1.0, w)
    sure |= exg_mask(rgb, thr) & (owner > 0)
    return np.where(owner > 0, w, 0).astype(np.float32), owner, sure


def _robust(x):
    """굵은 밝기 가운데 TRIM 백분위 픽셀의 (평균, 공분산) — 아주 어두운·밝은 꼬리에 끌리지 않는 중심·퍼짐."""
    lo, hi = np.percentile(x[:, 0], TRIM)
    core = x[(x[:, 0] >= lo) & (x[:, 0] <= hi)]
    if len(core) < 10:
        core = x
    return core.mean(0), np.cov(core.T)


def _rstd(x):
    """채널별 강건 표준편차 (MAD×1.4826)."""
    x = np.asarray(x, np.float64)
    return 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)


def _interior(cc, ppc):
    """잎 가장자리에서 MF_EDGE_CM 안쪽일수록 1 (중간 무늬를 줄이는 정도). 가장자리에서는 0."""
    sm = cv2.GaussianBlur(cc.astype(np.float32), (0, 0), max(0.7, MF_EDGE_CM * float(ppc)))
    return np.clip(2 * sm - 1, 0, 1)


def _guided(lab, a, ppc):
    """잎 픽셀끼리만, 밝기 경계는 살리며 MF_FINE_CM로 흐린 값 (가이드 필터, He et al. 2013: 가이드 = σ 1 px로 흐린 L*,
    가우스 창을 잎인 정도 a로 가중). 창 안 밝기 표준편차가 √GUIDE_EPS보다 작으면 평균, 크면 경계를 따름."""
    sig = max(0.7, MF_FINE_CM * float(ppc))
    w = np.asarray(a, np.float32)
    den = cv2.GaussianBlur(w, (0, 0), sig) + 1e-6

    def mean(x):
        if x.ndim == 3:
            return cv2.GaussianBlur(x * w[..., None], (0, 0), sig) / den[..., None]
        return cv2.GaussianBlur(x * w, (0, 0), sig) / den
    g = cv2.GaussianBlur(np.asarray(lab[..., 0], np.float32), (0, 0), 1.0)
    p = np.asarray(lab, np.float32)
    mg = mean(g)
    vg = np.maximum(mean(g * g) - mg * mg, 0)
    mp = mean(p)
    A = (mean(g[..., None] * p) - mg[..., None] * mp) / (vg[..., None] + GUIDE_EPS)
    B = mp - A * mg[..., None]
    return mean(A) * g[..., None] + mean(B)


def _bands(lab, a, cc, ppc):
    """→ (큰 명암 VLF, 중간 무늬 = 경계를 살려 MF_FINE_CM로 흐린 값 − VLF, 가장자리 안쪽 정도, 무늬 세기를 잴 픽셀)."""
    f1 = _guided(lab, a, ppc)
    vlf = coarse(lab, a, max(1.0, VLF_CM * float(ppc)))
    inm = _interior(cc, ppc)
    cm = cc & (inm >= 0.5)
    return vlf, f1 - vlf, inm, (cm if cm.sum() >= MIN_PX else cc)


def _mf_keep(band, cm, a, inm, tgt, ppc):
    """중간 무늬(_bands)에 곱할 배율 (픽셀·채널마다). 햇빛 사진의 중간 무늬 = 잎 본래 무늬 + 빛 무늬(해 든 자리·그림자·
    반사, 서로 무관)로 보면, 본래 무늬만 남기는 가장 좋은 한 배율은 (기준 세기 ÷ 이 사진 세기)²이다 (Wiener). 세기만 같게
    (기준 ÷ 이 사진) 하면 빛 무늬가 그 비율만큼 남는다 (TG-7 햇빛 사진: 비율 0.4–0.5 → 얼룩이 절반쯤 남았음).
    군데군데 센 얼룩은 둘레(MF_LOCAL_CM) 무늬 세기가 기준의 MF_C배 넘는 만큼 더 줄인다. 줄이기만 하고 MF_MIN 아래로는
    안 줄이며, 잎 가장자리 쪽(inm → 0)은 그대로. 빛이 고른 사진은 기준과 세기가 비슷해 거의 그대로."""
    t = np.asarray(tgt[3] if len(tgt) > 3 and tgt[3] is not None else MF_SELF, np.float64)
    s = np.maximum(_rstd(band[cm]), 1e-6)
    k = np.clip((t / s) ** 2, MF_MIN, 1.0)
    local = np.sqrt(coarse(band.astype(np.float32) ** 2, a, max(0.7, MF_LOCAL_CM * float(ppc))))
    g = np.clip(MF_C * t / np.maximum(local, 1e-6), MF_MIN, 1.0)
    keep = np.minimum(k, g)
    return 1 - (1 - keep) * inm[..., None]


TEX_CM = 0.05        # 잔결 세기는 0.05–0.3 cm 크기 무늬로 잼 — 픽셀 크기 잡음을 빼 축소판(1200 px)과 저장 그림(2000 px)이 같은 값


def _texture(lab, core, lf, ppc, wts):
    """잔결 세기: 잎 안 0.05–0.3 cm 크기 밝기 무늬(L*)의 MAD×1.4826 — 해상도와 반짝임 같은 튀는 점에 끌리지 않음.
    core: 잴 잎 픽셀, wts: 흐릴 때 쓰는 잎인 정도."""
    band = (coarse(lab, wts, max(0.5, TEX_CM * float(ppc))) - lf)[core][:, 0]
    return float(1.4826 * np.median(np.abs(band - np.median(band))))


def _plant_block(owner, labels, w, sure, p, sig):
    """식물 p의 (상자, 바꿀 수 있는 픽셀, 라벨 안, 잎인 정도, 확실한 잎) — 상자 안 배열들. 잎이 MIN_PX 미만이면 None."""
    m = owner == p["label"]
    if (m & (labels == p["label"]) & (w >= 0.5)).sum() < MIN_PX:
        return None
    sl = _box(m, int(3 * sig) + 2)
    mm = m[sl]
    return sl, mm, mm & (labels[sl] == p["label"]), np.where(mm, w[sl], 0).astype(np.float32), sure[sl] & mm


def _leaf_lf(lab, ww, sure, inl, sig, ppc):
    """→ (잎인 정도 a, 잎 픽셀로만 흐린 굵은 성분 lf, 분포를 잴 잎 픽셀 core).
      - 확실한 잎(식물 판정 잎 픽셀·되살린 반사·더한 잎 끝·작은 구멍) = 1
      - 라벨 안 나머지(닫힘 연산으로 메운 틈·잎에 붙은 펄라이트) = 둘레가 확실한 잎인 비율(ENC) × 초록 정도(ww): 잎이 겹친
        그늘진 틈은 잎과 같이 밝히고(안 밝히면 밝힌 잎 위 어두운 점), 바깥 흙과 이어진 틈·갈색 흙·펄라이트는 그대로
      - 라벨 밖 테두리 = 초록 정도(ww) × 둘레 잎보다 어두운 만큼 덜(밝기 비 DIM): 잎 그늘의 흙 알갱이를 밝히면 밝은 점"""
    sf = sure.astype(np.float32)
    lf0 = coarse(lab, sf, sig)
    y = lambda L: ((np.asarray(L, np.float64) + 16) / 116) ** 3
    r = y(lab[..., 0]) / np.maximum(y(lf0[..., 0]), 1e-6)
    ring = ww * np.clip((r - DIM[0]) / (DIM[1] - DIM[0]), 0, 1)
    enc = np.clip((cv2.GaussianBlur(sf * inl, (0, 0), max(0.7, ENC_CM * float(ppc))) - ENC[0]) / (ENC[1] - ENC[0]), 0, 1)
    a = np.where(sure, 1.0, np.where(inl, enc * ww, ring)).astype(np.float32)
    return a, coarse(lab, a, sig), inl & (a >= 0.5)


def stats(lin, labels, plants, ppc, thr=0.08, leaf=None):
    """식물별 (큰 명암 VLF의 중심, 공분산, 잔결 세기, 중간 무늬 세기(L*, a*, b*))를 plants[i]["look"]에,
    잎 자리를 plants[i]["look_leaf"]에 넣는다.
    lin: 보정된 선형 sRGB (저장 그림과 같은 처리). 잎 픽셀만 잰다 (식물 몸만: main_body, 잎인 정도: leaf_weight)."""
    from .color import linear_to_srgb
    labels = main_body(labels, ppc)
    w, owner, sure = leaf_weight(linear_to_srgb(np.clip(lin, 0, 1)), labels, ppc, thr, leaf)
    sig = max(1.0, LF_CM * float(ppc))
    sigv = max(sig, VLF_CM * float(ppc))
    for p in plants:
        blk = _plant_block(owner, labels, w, sure, p, sigv)
        if blk is None:
            continue
        sl, mm, inl, ww, su = blk
        lab = _lab(lin[sl])
        a, lf, cc = _leaf_lf(lab, ww, su, inl, sig, ppc)
        if cc.sum() < MIN_PX:
            continue
        vlf, band, _, cm = _bands(lab, a, cc, ppc)
        p["look"] = (*_robust(vlf[cc].astype(np.float64)), _texture(lab, cc, lf, ppc, a), _rstd(band[cm]))
        core = np.zeros(labels.shape, bool)
        core[sl] = cc
        p["look_leaf"] = leaf_record(core, labels.shape)


def _sqrtm(c):
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def transfer(cov_s, cov_t, ridge=1e-2):
    """평균을 뺀 분포 cov_s를 cov_t로 옮기는 선형 변환 T (x' = T x). 대칭이고 늘이거나 줄이기만 해서 색이 뒤섞이지 않는다."""
    eye = np.eye(len(cov_s))
    h = _sqrtm(np.asarray(cov_s) + ridge * eye)
    ih = np.linalg.inv(h)
    return ih @ _sqrtm(h @ (np.asarray(cov_t) + ridge * eye) @ h) @ ih


def soften(lf, tgt, ridge=1e-2):
    """맞춘 굵은 성분 중 목표 분포에서 마할라노비스 거리 SOFT_R 넘게 먼 색(그늘·반사가 덜 펴진 곳)은 넘는 만큼을 SOFT_K배로.
    방향(색 쪽)은 그대로 두고 거리만 줄인다 — 깊은 그늘은 밝히고 푸른 기운도 함께 줄어든다."""
    mu = np.asarray(tgt[0])
    h = _sqrtm(np.asarray(tgt[1]) + ridge * np.eye(3))
    z = (lf - mu) @ np.linalg.inv(h)
    r = np.linalg.norm(z, axis=1)
    k = np.where(r > SOFT_R, (SOFT_R + (r - SOFT_R) * SOFT_K) / np.maximum(r, 1e-9), 1.0)
    return mu + (z * k[:, None]) @ h


def _pool(looks):
    """기준 식물 여러 장 → (중심, 공분산, 잔결 세기, 중간 무늬 세기): 장마다의 분포를 합친 것.
    중간 무늬 세기는 가장 약한 장(채널마다): 흐린 날 기준 사진에도 해가 잠깐 든 자리가 있어(TG-7 11/03 10시 L* 2.0 대
    8시 1.5) 평균을 쓰면 그 얼룩이 다른 사진에도 남는다."""
    mus = np.array([lk[0] for lk in looks])
    cov = np.mean([lk[1] for lk in looks], axis=0)
    if len(looks) > 1:
        cov = cov + np.cov(mus.T, bias=True)
    tex = [lk[2] for lk in looks if len(lk) > 2]
    mf = [lk[3] for lk in looks if len(lk) > 3 and lk[3] is not None]
    return mus.mean(0), cov, (float(np.mean(tex)) if tex else None), (np.min(mf, axis=0) if mf else None)


def _ref_plant(p, r):
    """기준 사진 r에서 식물 p와 같은 식물이고 포화가 적은(REF_GLARE 이하) 것, 없으면 None.
    같은 식물 = 이름이 같고 중심이 SAME_ID_NEAR 안(시계열로 번호를 이은 경우, track.py; 카메라가 움직여도),
    또는 중심이 NEAR 안."""
    cand = [q for q in r.plants if "look" in q]
    if not cand:
        return None
    dist = lambda q: np.hypot(q["cx"] - p["cx"], q["cy"] - p["cy"])
    same = [q for q in cand if p.get("id") and q.get("id") == p.get("id") and dist(q) < SAME_ID_NEAR]
    q = same[0] if same else min(cand, key=dist)
    ok = (bool(same) or dist(q) < NEAR) and q["glare_frac"] <= REF_GLARE
    return q if ok else None


def assign_targets(frames, frame_ok):
    """식물마다 같은 날 기준(빛이 고른 사진의 같은 식물: 중심이 NEAR 안, 포화 비율 REF_GLARE 이하)을 모아 목표 분포를 정한다.
    그날 기준이 없으면 NEAR_HOURS 안의 다른 날 기준 사진을 시간이 가까운 순으로 NEAR_REFS장까지 쓴다.
    → plants[i]["look_target"] = (중심, 공분산, 잔결 세기), plants[i]["look_refs"] = 쓴 기준 사진 수 (0 = 기준 없이 퍼짐만 줄임),
    plants[i]["look_hours"] = 다른 날 기준을 썼을 때 가장 먼 시간 차 (같은 날이면 0),
    plants[i]["look_support"] = 같은 날 기준 식물들의 (잎 자리, 중심) — 잎 자리 안 포화를 잎으로 되살릴 때 씀.
    다른 날 기준의 잎 자리는 여기 안 쓴다: TG-7 11/02 16시를 16시간 뒤 사진의 잎 자리로 보면, 밤새 자란 잎 자리에 든 펄라이트
    포화가 잎으로 되살려져 회녹색 얼룩이 됐다.
    plants[i]["look_tip_support"] = 맞춤에 쓴 기준 식물 전부의 잎 자리 — 그늘진 잎 끝을 찾을 때만 (with_shaded_tips; 다른
    날이면 더 초록인 픽셀만: TIP_EXG_NEAR). 그늘진 잎 끝은 어두운 초록이라 드러난 펄라이트와 헷갈리지 않는다.
    frame.props["look"]에 그 사진에 쓴 방식을 적는다. frame_ok(frame) → 기준 사진이 될 수 있는지 (차트 경고 없음 등)."""
    days = {}
    for f in frames:
        if any("look" in p for p in f.plants):
            days.setdefault(f.time.date() if f.time else id(f), []).append(f)
    ok_all = [f for fs in days.values() for f in fs if f.time is not None and frame_ok(f)]
    for fs in days.values():
        refs = [f for f in fs if frame_ok(f)]
        for f in fs:
            n_same, n_near, n_none, hours, counts = 0, 0, 0, [], []
            others = [] if f.time is None else sorted(
                (r for r in ok_all if r.time.date() != f.time.date()
                 and abs((r.time - f.time).total_seconds()) <= NEAR_HOURS * 3600),
                key=lambda r: abs((r.time - f.time).total_seconds()))
            for p in f.plants:
                for key in ("look_target", "look_support", "look_tip_support", "look_hours"):
                    p.pop(key, None)
                if "look" not in p:
                    continue
                qs = [q for q in (_ref_plant(p, r) for r in refs) if q is not None]
                h = 0.0
                if not qs:                                  # 그날 기준이 없으면 가까운 날 기준 사진
                    for r in others:
                        q = _ref_plant(p, r)
                        if q is not None:
                            qs.append(q)
                            h = max(h, abs((r.time - f.time).total_seconds()) / 3600)
                            if len(qs) >= NEAR_REFS:
                                break
                if qs:
                    p["look_target"], p["look_refs"], p["look_hours"] = _pool([q["look"] for q in qs]), len(qs), h
                    leaf = [(q["look_leaf"], (q["cx"], q["cy"])) for q in qs if "look_leaf" in q]
                    p["look_tip_support"] = leaf
                    if h == 0:                              # 포화 되살리기 잎 자리는 같은 날 기준만: 밤새 자라고 움직임
                        p["look_support"] = leaf
                    counts.append(len(qs))
                    if h > 0:
                        n_near += 1
                        hours.append(h)
                    else:
                        n_same += 1
                else:
                    mu, cov = p["look"][:2]
                    k = min(1.0, SELF_L_STD / max(float(np.sqrt(cov[0, 0])), 1e-6))
                    p["look_target"], p["look_refs"], p["look_hours"] = (mu, cov * k * k, None, None), 0, 0.0
                    n_none += 1
            total = n_same + n_near + n_none
            if not counts:
                f.props["look"] = "기준 사진 없음 — 식물 안 밝기 차이만 줄임"
                continue
            k = f"{min(counts)}장" if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}장"
            parts = []
            if n_same:
                parts.append(f"같은 날 {n_same}개")
            if n_near:
                parts.append(f"가까운 날 {n_near}개 (최대 {max(hours):.0f}시간 차)")
            f.props["look"] = f"빛이 고른 사진에 맞춤 (식물 {n_same + n_near}/{total}개: {', '.join(parts)}, 기준 {k})"


def match_plants(plants, ref_plants, by_id=False):
    """같은 사진을 다른 크기로 다시 나눈 식물(plants)에 원래 식물(ref_plants)의 목표를 붙인다.
    by_id면 같은 이름끼리만(분석 때 나눈 것을 그대로 쓴 경우, track.split_like), 아니면 가장 가까운 중심."""
    src = [q for q in ref_plants if "look_target" in q]
    named = {q.get("id"): q for q in src if q.get("id")}
    for p in plants:
        if not src:
            break
        if by_id:
            q = named.get(p.get("id")) if p.get("id") else None
            ok = q is not None
        else:
            q = min(src, key=lambda q: np.hypot(q["cx"] - p["cx"], q["cy"] - p["cy"]))
            ok = np.hypot(q["cx"] - p["cx"], q["cy"] - p["cy"]) < NEAR
        if ok:
            p["look_target"] = q["look_target"]
            for key in ("look_support", "look_tip_support", "look_hours"):
                if key in q:
                    p[key] = q[key]
    return plants


def apply(lin, labels, plants, ppc, thr=0.08, leaf=None):
    """plants[i]["look_target"]가 있는 식물을 목표 분포에 맞춘 선형 sRGB 복사본.
    픽셀마다 잎인 정도(leaf_weight)만큼만 바꾼다: 굵은 성분을 옮기는 양 × 잎인 정도 — 식물 라벨 안의 흙 틈·펄라이트는 그대로,
    잎·흙이 섞인 가장자리 픽셀은 섞인 만큼. 잔결 줄이기·밝은 점 누르기는 잎 가장자리에서 EDGE_CM 안쪽부터 (가장자리의
    자연스러운 어두운 테는 그대로). leaf: 색과 상관없이 잎인 픽셀 (되살린 잎 반사)."""
    from .color import linear_to_srgb
    out = np.array(lin, np.float32, copy=True)
    labels = np.asarray(labels, np.int32)
    w, owner, sure = leaf_weight(linear_to_srgb(np.clip(out, 0, 1)), labels, ppc, thr, leaf)
    sig = max(1.0, LF_CM * float(ppc))
    sigv = max(sig, VLF_CM * float(ppc))
    esig = max(0.5, EDGE_CM * float(ppc))
    for p in plants:
        tgt = p.get("look_target")
        if tgt is None:
            continue
        blk = _plant_block(owner, labels, w, sure, p, sigv)
        if blk is None:
            continue
        sl, mm, inl, w0, su = blk
        x = out[sl]                                    # 보기(view): 고치면 out에 들어감
        lab = _lab(x)
        ww, lf, cc = _leaf_lf(lab, w0, su, inl, sig, ppc)
        if cc.sum() < MIN_PX:
            continue
        # 잔결 위 성분 = 큰 명암(VLF: 분포를 기준에 맞춤) + 중간 무늬(세기만 줄임 — 해 든 자리·그림자·반사 얼룩;
        # 잎 가장자리 쪽은 덜: 자연스러운 어두운 테)
        vlf, band, inm, cm = _bands(lab, ww, cc, ppc)
        mu, cov = _robust(vlf[cc].astype(np.float64))
        sel = mm & (ww > 0)
        src = (vlf + band)[sel].astype(np.float64)
        v2 = soften((vlf[sel] - mu) @ transfer(cov, tgt[1]).T + np.asarray(tgt[0]), tgt)
        lf2 = v2 + (band * _mf_keep(band, cm, ww, inm, tgt, ppc))[sel]
        # 굵은 성분을 옮기는 양을 빛의 양 배율(채널별)로: 어두운 픽셀(흙·섞인 가장자리)은 같은 비율만 바뀌어 검게 타지 않음
        lf_lin = np.clip(lab_d50_to_linear_srgb(src), 1e-4, None)
        gain = np.clip(np.clip(lab_d50_to_linear_srgb(lf2), 1e-4, None) / lf_lin, *GAIN)
        a = ww[sel]
        x1 = x[sel] * gain ** a[:, None]
        y = x.copy()
        y[sel] = x1
        lab1 = _lab(y)
        lf1 = coarse(lab1, ww, sig)
        k = 1.0
        if len(tgt) > 2 and tgt[2]:                    # 잔결 세기도 기준 식물만큼으로 (줄이기만)
            k = float(np.clip(tgt[2] / max(_texture(lab1, cc, lf1, ppc, ww), 1e-6), HF_MIN, 1.0))
        hf = (lab1 - lf1)[sel].astype(np.float64)
        hf2 = hf * k
        hf2[:, 0] = np.minimum(hf2[:, 0], HF_CAP)
        hf2[:, 1:] = np.clip(hf2[:, 1:], -HF_CAP, HF_CAP)
        # 잔결 줄이기·밝은 점 누르기: 잎 가장자리 안쪽의 초록 잎 픽셀만 (펄라이트·무채색 포화를 잎 색으로 바꾸지 않게)
        inn = np.clip(2 * cv2.GaussianBlur(cc.astype(np.float32), (0, 0), esig) - 1, 0, 1)[sel] * a * (su | (w0 >= 0.5))[sel]
        j = inn > 0
        res = x1.astype(np.float64)
        res[j] = lab_d50_to_linear_srgb(lab1[sel][j] + inn[j, None] * (hf2[j] - hf[j]))
        x[sel] = np.clip(res, 0, None).astype(np.float32)
    return out
