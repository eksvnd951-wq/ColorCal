"""미니 컬러체커 자동 검출과 색칸 샘플링.

검출 원리: 검은 패드 안의 색칸 창은 '어두운 영역 속 구멍'이다.
어두운 픽셀 마스크의 구멍(hole) 중 사각형에 가까운 것을 후보로 잡고,
네 꼭짓점 배정 8가지(회전 4 × 뒤집기 2)마다 24칸을 샘플링해
기준값에 아핀 맞춤했을 때 ΔE00이 가장 작은 배정을 고른다.
→ 카드가 어느 방향으로 놓여도, 패드가 어두운 배경(흙, 검은 트레이)과 붙어도 찾는다.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import reference as ref
from .color import delta_e_2000, linear_srgb_to_lab_d50, srgb_to_linear

CELL = 60                      # 정면 보정한 차트에서 한 칸 크기(px)
INSET = 0.25                   # 칸 가장자리에서 이만큼(비율) 안쪽만 샘플링 → 꼭짓점 오차에 강함
WORK_MAX = 1600                # 검출용 축소 이미지의 긴 변
DARK_THRESHOLDS = (45, 65, 85, 110, 135, 160)   # 135·160: 햇빛을 받아 회색으로 보이는 패드 (TG-7, 검은 트레이 위)
DE_ACCEPT = 10.0               # 아핀 맞춤 후 평균 ΔE00이 이보다 크면 차트가 아님
DE_TINTED = 17.0               # 색 조명(보라·빨강 LED)에서는 아핀으로 다 못 맞춰 ΔE가 12–15 → 이보다 작고
ORIENT_MARGIN = 6.0            # 같은 후보의 다른 방향 7가지보다 이만큼 이상 잘 맞으면 차트 (차트 아닌 구멍은 8방향 모두 ≈ 22–25)
TINT_SAT = 0.2                 # 그리고 칸 색이 진해야 (칸별 max−min 중앙값; LED 아래 차트 0.35–0.70, 글씨 쓴 흰 라벨 0.04)
N_CAND = 40                    # 넓이 순·색 퍼짐 순으로 각각 이만큼 후보를 봄
CLIP_HI, CLIP_LO = 0.995, 0.002
RAW_CLIP_ANY = 0.01            # RAW 칸에서 포화 픽셀이 이 비율을 넘으면 칸 전체를 포화로 본다
FEW_MIN = 3                    # RAW에서 이전 위치로 샘플링할 때 최소한 남아야 하는 포화 안 된 칸 수
_DST = np.float32([[0, 0], [ref.COLS * CELL, 0], [ref.COLS * CELL, ref.ROWS * CELL], [0, ref.ROWS * CELL]])


@dataclass
class Detection:
    quad: np.ndarray          # (4,2) 원본 px. 순서: A1쪽 모서리, F1쪽, F4쪽, A4쪽
    rgb: np.ndarray           # (24,3) 칸별 중앙값 sRGB 0–1 (reference.NAMES 순서)
    std: np.ndarray           # (24,3) 칸 안 표준편차
    clip: np.ndarray          # (24,) 포화(0 또는 255) 픽셀 비율
    fit_de: float             # 아핀 맞춤 후 평균 ΔE00 (검출 신뢰도, 낮을수록 좋음)
    px_per_cm: float = np.nan
    scale_src: str = ""       # "pad"(패드 외곽) 또는 "window"(색칸 창)
    pad_quad: np.ndarray = field(default=None, repr=False)
    mode: str = "auto"        # auto / tracked / fixed
    clip_ch: np.ndarray = field(default=None, repr=False)   # RAW: (24,3) 칸·채널별 포화 픽셀 비율 (살아 있는 채널을 맞춤에 씀)

    @property
    def center(self):
        return self.quad.mean(0)


def to_uint8(img):
    if img.dtype == np.uint8:
        return img
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def warp_chart(img_u8, quad, cell=CELL):
    dst = _DST * (cell / CELL)
    H = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img_u8, H, (ref.COLS * cell, ref.ROWS * cell), flags=cv2.INTER_LINEAR)


def _cells(warped):
    a, b = int(CELL * INSET), int(CELL * (1 - INSET))
    n = warped.shape[-1] if warped.ndim == 3 else 1
    cells = warped.reshape(ref.ROWS, CELL, ref.COLS, CELL, n)[:, a:b, :, a:b]      # (4, k, 6, k, n)
    return cells.transpose(0, 2, 1, 3, 4).reshape(ref.ROWS * ref.COLS, -1, n)


def sample_patches(img, quad, clip_mask=None):
    """img: uint8 또는 0–1 float(sRGB 인코딩). clip_mask(RAW 센서 포화, (H,W) 또는 채널별 (H,W,3))를 주면
    포화 비율은 그 마스크(어느 채널이든 포화)로 센다."""
    f = img.astype(np.float32) / 255 if img.dtype == np.uint8 else np.asarray(img, np.float32)   # 복사 없이 (큰 사진에서 느림)
    cells = _cells(warp_chart(f, quad))
    rgb = np.median(cells, axis=1)
    std = cells.std(axis=1)
    if clip_mask is None:
        clip = ((cells >= CLIP_HI).any(-1) | (cells <= CLIP_LO).all(-1)).mean(1)
    else:                               # RAW: 칸 안에 포화가 조금이라도 있으면 나머지 픽셀도 포화 직전이라 칸 전체를 뺀다
        m = clip_mask.any(-1) if clip_mask.ndim == 3 else clip_mask
        clip = _cells(warp_chart(m.astype(np.float32), quad))[..., 0].mean(1)
        clip = np.where(clip > RAW_CLIP_ANY, 1.0, clip)
    return rgb, std, clip


def channel_clip(clip_mask, quad):
    """채널별 RAW 포화 마스크 (H,W,3) → 칸·채널별 포화 픽셀 비율 (24,3). 채널 구분이 없으면 None.
    포화 칸이라도 살아 있는 채널(비율 ≤ correct.CENSOR)은 맞춤에 쓴다 (correct.fit_joint_filled)."""
    if clip_mask is None or np.ndim(clip_mask) != 3:
        return None
    return _cells(warp_chart(np.asarray(clip_mask).astype(np.float32), quad)).mean(1)


def quick_fit_de(rgb, clip):
    """아핀(3×4) 맞춤 후 평균 ΔE00 — 차트인지, 방향이 맞는지 판정용."""
    ok = clip < 0.2
    if ok.sum() < 8:                     # 노출 과다로 밝은 칸이 포화돼도 어두운 칸 8개면 방향을 가린다
        return np.inf
    lin = srgb_to_linear(rgb)
    F = np.c_[lin, np.ones(len(lin))]
    W, *_ = np.linalg.lstsq(F[ok], ref.REF_LIN[ok], rcond=None)
    de = delta_e_2000(linear_srgb_to_lab_d50(F @ W), ref.REF_LAB)
    return float(de[ok].mean())


def _orderings(quad):
    q = np.asarray(quad, dtype=np.float64)
    return [np.roll(q, -k, axis=0) for k in range(4)] + [np.roll(q[::-1], -k, axis=0) for k in range(4)]


def _sides(quad):
    e = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    return max(a, b), min(a, b)


def _candidates(small):
    """어두운 패드 속 밝은 구멍(색칸 창 후보) → [(네 점, 패드 네 점|None, 넓이)].
    넓은 것 N_CAND개 + 색이 여러 가지인 것(창 안 a*b* 퍼짐) N_CAND개. 결이 있는 매트·종이는 구멍이 수백 개라
    작게 찍힌 차트 창이 넓이 순위에서 밀려나므로, 색 퍼짐 순위로 한 번 더 뽑는다."""
    v = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 2]
    ab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)
    area_img = v.size
    k = np.ones((3, 3), np.uint8)
    out = []
    for t in DARK_THRESHOLDS:
        mask = cv2.morphologyEx(((v < t) * 255).astype(np.uint8), cv2.MORPH_CLOSE, k)
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for i, c in enumerate(contours):
            parent = hier[0][i][3]
            if parent == -1:
                continue                     # 바깥 윤곽(어두운 덩어리)은 건너뛰고 구멍만 본다
            area = cv2.contourArea(c)
            if not (150 < area < 0.3 * area_img):
                continue
            rect = cv2.minAreaRect(c)
            w, h = rect[1]
            if min(w, h) < 8 or area / (w * h) < 0.7 or max(w, h) / min(w, h) > 1.8:
                continue
            pad = None
            prect = cv2.minAreaRect(contours[parent])
            pw, ph = prect[1]
            if min(pw, ph) > 0:
                pfill = cv2.contourArea(contours[parent]) / (pw * ph)
                ratio = max(pw, ph) / max(w, h)
                if pfill > 0.85 and max(pw, ph) / min(pw, ph) < 1.35 and 1.4 < ratio < 3.5:
                    pad = cv2.boxPoints(prect)
            x, y, bw, bh = cv2.boundingRect(c)
            spread = float(np.sqrt(ab[y:y + bh, x:x + bw].reshape(-1, 2).var(0).sum()))
            out.append((cv2.boxPoints(rect), pad, area, spread))
    by_area = sorted(out, key=lambda x: -x[2])[:N_CAND]
    by_color = sorted(out[:], key=lambda x: -x[3])[:N_CAND]
    seen = {id(x) for x in by_area}
    return [x[:3] for x in by_area + [x for x in by_color if id(x) not in seen]]


def _scaled(quad, k):
    c = quad.mean(0)
    return (quad - c) * k + c


def measure_pad(small, quad_small):
    """패드 외곽을 '반치폭' 경계로 잰다: 임계값 = (패드 테두리 밝기 + 바깥 배경 밝기) / 2.
    노출이 바뀌어도 같은 경계가 잡힌다. 배경이 패드만큼 어두우면(흙, 검은 트레이) None."""
    v = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)        # 휘도: 조명 색이 바뀌어도 경계가 덜 흔들림
    h, w = v.shape

    def region(k_in, k_out):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [_scaled(quad_small, k_out).astype(np.int32)], 1)
        cv2.fillPoly(m, [_scaled(quad_small, k_in).astype(np.int32)], 0)
        return m.astype(bool)

    ring, bg = region(1.15, 1.7), region(3.0, 3.6)     # 패드 테두리(창 1.15–1.7배), 바깥(3–3.6배)
    if ring.sum() < 50 or bg.sum() < 50:
        return None
    pad_v, bg_v = np.median(v[ring]), np.median(v[bg])
    if bg_v - pad_v < 30:
        return None
    mask = (v < (pad_v + bg_v) / 2).astype(np.uint8)
    cv2.fillPoly(mask, [_scaled(quad_small, 1.05).astype(np.int32)], 1)   # 창 안(밝은 색칸)도 패드에 포함
    n, lab = cv2.connectedComponents(mask)
    c = quad_small.mean(0).astype(int)
    if not (0 <= c[1] < h and 0 <= c[0] < w):
        return None
    comp = (lab == lab[c[1], c[0]]).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    pw, ph = rect[1]
    if min(pw, ph) == 0:
        return None
    fill = cv2.contourArea(cnt) / (pw * ph)
    ratio = max(pw, ph) / _sides(quad_small)[0]
    if fill < 0.85 or max(pw, ph) / min(pw, ph) > 1.35 or not (1.6 < ratio < 2.8):
        return None
    return cv2.boxPoints(rect)


def refine_window(img, quad, reach=0.35):
    """색칸 창 네 변을 '반치폭' 경계로 다시 잡는다 → 새 네 점 (같은 순서, 못 잡으면 None).
    작게 찍힌 차트(칸 하나가 십몇 px)는 흐림만큼 창이 커 보여(변마다 1–2 px) 창으로 잰 px/cm가 몇 % 커진다.
    변마다 바깥(패드)→안(색칸) 밝기 단면을 변을 따라 평균 내고, 두 밝기의 가운데를 지나는 곳으로 변을 옮긴다."""
    g = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    r = reach * _sides(q)[0] / ref.COLS                       # 칸 크기의 reach배까지 안팎을 본다
    offs = np.arange(-r, r + 1e-9, 0.25)
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        e = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-e[1], e[0]])
        n = n if np.dot(c - p0, n) > 0 else -n                # 창 안쪽
        t = np.linspace(0.1, 0.9, max(8, int(np.linalg.norm(p1 - p0))))
        pts = p0 + np.outer(t, p1 - p0)                       # 변 위 점들 × 안팎 거리
        xy = pts[:, None, :] + offs[None, :, None] * n
        prof = cv2.remap(g, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR).mean(0)
        dark, bright = prof[offs < -0.5 * r].mean(), prof[offs > 0.5 * r].mean()
        if bright - dark < 15:
            return None
        cross = np.nonzero((prof[:-1] < (dark + bright) / 2) & (prof[1:] >= (dark + bright) / 2))[0]
        if not len(cross):
            return None
        j = cross[np.argmin(np.abs(offs[cross]))]
        mid = (dark + bright) / 2
        o = offs[j] + (mid - prof[j]) / (prof[j + 1] - prof[j]) * (offs[j + 1] - offs[j])
        lines.append((p0 + o * n, e))
    out = []
    for i in range(4):                                          # 꼭짓점 i = 변 i-1과 변 i의 교점
        (a, ea), (b, eb) = lines[i - 1], lines[i]
        s = np.linalg.solve(np.c_[ea, -eb], b - a)
        out.append(a + s[0] * ea)
    out = np.array(out)
    ratio = np.array(_sides(out)) / np.array(_sides(q))
    return out if np.all(np.abs(ratio - 1) < 0.15) else None


def _scale(quad, pad_quad):
    if pad_quad is not None:
        long_, short = _sides(pad_quad)
        return float(long_ / ref.PAD_LONG_CM + short / ref.PAD_SHORT_CM) / 2, "pad"
    long_, short = _sides(quad)
    return float(long_ / ref.WINDOW_LONG_CM + short / ref.WINDOW_SHORT_CM) / 2, "window"


def detect(img, prev=None, sample=None, clip=None, work_max=WORK_MAX):
    """img: RGB (uint8 또는 0–1 float). prev: 이전 프레임 Detection(있으면 가까운 후보 우선, 실패 시 재사용).
    RAW일 때: img는 보기용 이미지(차트 찾기), sample은 칸 값을 읽을 선형 RAW(sRGB 인코딩), clip은 센서 포화 마스크.
    work_max: 후보를 찾을 축소 그림의 긴 변 (차트가 작게 찍힌 사진은 키워야 창이 보임)."""
    img_u8 = to_uint8(img)
    src = img_u8 if sample is None else sample
    if src.dtype == np.uint8:                          # 후보 × 방향 8가지마다 다시 바꾸지 않게 한 번만
        src = src.astype(np.float32) / 255
    h, w = img_u8.shape[:2]
    s = min(1.0, work_max / max(h, w))
    small = cv2.resize(img_u8, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_u8
    diag = np.hypot(h, w)

    cands = _candidates(small)
    best = tinted = None
    for box, _, _ in cands:
        tries = []
        for q in _orderings(box / s):
            rgb, std, cl = sample_patches(src, q, clip)
            de = quick_fit_de(rgb, cl)
            score = de
            if prev is not None:                       # 이전 위치에서 멀수록 약간 불리하게
                score += 5 * np.linalg.norm(q.mean(0) - prev.center) / diag
            tries.append((score, de, q, rgb, std, cl))
        tries.sort(key=lambda t: t[0])
        top = tries[0]
        if best is None or top[0] < best[0]:
            best = top
        colorful = np.median(np.ptp(top[3], axis=1)) >= TINT_SAT
        if (top[1] < DE_TINTED and np.isfinite(tries[1][1]) and tries[1][1] - top[1] >= ORIENT_MARGIN and colorful
                and (tinted is None or top[0] < tinted[0])):
            tinted = top                               # 색 조명: 맞춤은 덜 되지만 한 방향만 뚜렷이 맞음

    if best is not None and best[1] >= DE_ACCEPT:
        best = tinted
    if best is not None:
        _, de, q, rgb, std, cl = best
        pad = measure_pad(small, q * s)
        pad = None if pad is None else pad / s
        ppc, scale_src = _scale(q, pad)
        return Detection(q, rgb, std, cl, de, ppc, scale_src, pad, "auto", channel_clip(clip, q))

    if prev is not None:                               # 검출 실패 → 이전 위치에서 그대로 샘플링
        return sample_fixed(img_u8, prev.quad, prev, mode="tracked", sample=sample, clip=clip)
    return None


def sample_fixed(img, quad, like=None, mode="fixed", sample=None, clip=None, accept=DE_ACCEPT):
    """고정 좌표(카메라·카드가 안 움직일 때)에서 샘플링. sample·clip은 detect와 같음(RAW).
    accept: 이 ΔE 이상이면 차트가 아님 (이미 찾은 창을 다시 읽을 때는 색 조명 한계 DE_TINTED)."""
    quad = np.asarray(quad, dtype=np.float64)
    rgb, std, cl = sample_patches(to_uint8(img) if sample is None else sample, quad, clip)
    de = quick_fit_de(rgb, cl)
    # RAW: 밝은 칸이 거의 다 포화돼 차트인지 판정할 칸이 모자라도, 같은 자리의 남은 칸으로 빛의 세기·색은 잴 수 있다 (joint 모델)
    few = sample is not None and not np.isfinite(de) and (cl < 0.2).sum() >= FEW_MIN
    if not few and (not np.isfinite(de) or de >= accept):
        return None
    if like is not None and like.scale_src:
        ppc, src, pad = like.px_per_cm, like.scale_src, like.pad_quad
    else:
        (ppc, src), pad = _scale(quad, None), None
    return Detection(quad, rgb, std, cl, de, ppc, src, pad, mode, channel_clip(clip, quad))
