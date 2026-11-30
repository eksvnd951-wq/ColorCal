"""잎 끝 단위 모양 — 잎마다 칠한 마스크 없이, 식물 윤곽에서 튀어나온 잎 끝을 찾아 잰다.

위에서 찍으면 잎이 겹치고 색이 같아 잎 한 장의 경계는 모른다. 그래도 바깥으로 튀어나온 잎 끝은 대개 보인다.
  1. 식물 밑동(base)에서 잎 안으로만 걸어간 거리(지오데식 거리)를 픽셀마다 잰다. 휜 잎도 잎을 따라 잰다.
  2. 윤곽을 한 바퀴 돌며 그 거리가 봉우리인 곳 = 잎 끝, 두 잎 끝 사이 골짜기 = 잎 사이 틈.
     봉우리가 양옆 골짜기보다 TIP_PROM_CM 이상 높아야 잎 끝 (작은 톱니·물결은 아님).
  3. 잎 끝마다 (옆 식물·사진 가장자리와 맞닿은 잎 끝은 뺌)
       tip_reach = 잎 끝이 양옆 골짜기보다 튀어나온 길이 (cm). 잎이 아래로 처지거나 안으로 말리면 짧아진다.
       tip_width = 잎 끝에서 TIP_DEPTH_CM 안쪽까지 잎 넓이 ÷ TIP_DEPTH_CM = 끝 부분의 평균 폭 (cm).
                   잎 가장자리가 위로 말리면(통처럼) 위에서 본 폭이 좁아진다. 끝이 둥글고 넓으면 크다.
  식물 값은 바깥쪽 다 자란 잎 끝들의 중앙값 + 잰 잎 끝 개수 (tip_summary).
못 보는 것: 다른 잎 위에 얹혀 윤곽 안쪽에 있는 잎 끝, 위로 선 어린 잎. 겹친 잎이 많을수록 잎 끝 개수가 실제보다 적다.
"""
import cv2
import numpy as np

TIP_PROM_CM = 0.5      # 잎 끝은 양옆 골짜기보다 이만큼 이상 튀어나와야 함
TIP_DEPTH_CM = 0.5     # tip_width를 잴 끝 부분 깊이
TIP_SMOOTH_CM = 0.1    # 윤곽 위 거리 신호를 이만큼 흐려 픽셀 계단을 지움
TIP_EDGE_PX = 3        # 잎 끝 점이 이 거리 안에서 다른 개체·사진 가장자리와 닿으면 뺌
TIP_OUTER = 0.5        # 식물 값은 튀어나온 길이가 가장 긴 잎 끝의 이 비율 이상인 잎 끝(바깥 큰 잎)만
TIP_OPEN_CM = 0.25     # 잎 끝을 찾기 전에 이보다 가는 털(흙 경계의 들쭉날쭉한 조각)을 지움
_K4 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_K8 = np.ones((3, 3), np.uint8)


def _base(m):
    """밑동: 식물 무게중심에 가장 가까운, 잎 속 깊은 곳 (거리변환 상위). 로제트는 가운데가 밑동."""
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(dt >= 0.3 * dt.max())
    cy, cx = np.nonzero(m)
    i = int(np.argmin((ys - cy.mean()) ** 2 + (xs - cx.mean()) ** 2))
    return int(ys[i]), int(xs[i])


def geodesic(m, src):
    """마스크 안으로만 걸어간 거리(px, 닿지 않는 곳은 inf). 십자·네모 팽창을 번갈아 = 팔각형 거리
    (유클리드와 8% 안). 한 걸음 = 1 px."""
    m = m.astype(np.uint8)
    out = np.full(m.shape, np.inf)
    cur = np.zeros_like(m)
    cur[src] = 1
    out[src] = 0
    step = 0
    while True:
        step += 1
        nxt = cv2.dilate(cur, _K8 if step % 2 else _K4) & m
        new = (nxt > 0) & ~np.isfinite(out)
        if not new.any():
            return out
        out[new] = step
        cur = nxt


def _smooth_wrap(s, sig):
    r = int(3 * sig) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    k /= k.sum()
    return np.convolve(np.r_[s[-r:], s, s[:r]], k, mode="valid")


def peaks_valleys(s, prom):
    """닫힌 곡선 위 신호 s에서 양옆 골짜기보다 prom 이상 높은 봉우리와 그 사이 골짜기.
    극대·극소를 번갈아 늘어놓고, 높이 차가 가장 작은 이웃 쌍을 prom 이상이 될 때까지 지운다 (지속성 단순화).
    돌려주는 것: [(봉우리, 다음 골짜기)] 순서대로 — 봉우리 i의 왼쪽 골짜기는 i−1번째 항목의 골짜기."""
    n = len(s)
    d = np.sign(np.diff(np.r_[s, s[0]]))
    for i in range(n):                                        # 평평한 곳은 앞 기울기를 이어 받음
        if d[i] == 0:
            d[i] = d[i - 1] if d[i - 1] else 1
    ext = [i for i in range(n) if d[i - 1] != d[i]]           # 들어오는 기울기와 나가는 기울기가 다른 점 = 극값
    ext = [(i, d[i - 1] > 0) for i in ext]                    # (위치, 극대?)
    if len(ext) < 2:
        return []
    while len(ext) > 2:
        h = [abs(s[ext[j][0]] - s[ext[(j + 1) % len(ext)][0]]) for j in range(len(ext))]
        j = int(np.argmin(h))
        if h[j] >= prom:
            break
        a, b = j, (j + 1) % len(ext)
        for t in sorted((a, b), reverse=True):
            ext.pop(t)
    if len(ext) == 2:
        (p, ismax), (q, _) = ext
        if abs(s[p] - s[q]) < prom:
            return []
        return [(p, q)] if ismax else [(q, p)]
    if not ext[0][1]:
        ext = ext[1:] + ext[:1]
    return [(ext[j][0], ext[j + 1][0]) for j in range(0, len(ext), 2)]


def _seg(n, a, b):
    """닫힌 윤곽 위 a→b 구간 인덱스 (a > b면 한 바퀴 넘어감)."""
    return np.arange(a, b + 1) % n if a <= b else np.r_[np.arange(a, n), np.arange(0, b + 1)]


def leaf_tips(m, ppc, k=None, near=None, base=None):
    """식물 마스크 m(bool)의 잎 끝 목록. 각 항목: x, y(px), reach, width(cm), free(맞닿지 않음), seg(그 잎 끝의 가장자리 점).
    k, near: 이 식물 라벨과 plant._other_near 결과 — 옆 개체와 맞닿은 잎 끝을 가림. base: (y, x) 밑동."""
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) < 50:
        return []
    pad = 2
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    y1, x1 = min(H, ys.max() + pad + 1), min(W, xs.max() + pad + 1)
    mc = m[y0:y1, x0:x1].astype(np.uint8)
    r = int(round(TIP_OPEN_CM * ppc / 2))
    if r >= 1:                                           # 가는 털을 지운 마스크로 잎 끝을 찾음 (잎은 그보다 넓다)
        mc = cv2.morphologyEx(mc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if not mc.any():
        return []
    n, cc, st, _ = cv2.connectedComponentsWithStats(mc, connectivity=8)
    if base is None:
        main = cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        by, bx = _base(main)
    else:
        by, bx = int(base[0]) - y0, int(base[1]) - x0
        if not (0 <= by < mc.shape[0] and 0 <= bx < mc.shape[1]) or not mc[by, bx]:
            yy, xx = np.nonzero(mc)
            i = int(np.argmin((yy - by) ** 2 + (xx - bx) ** 2))
            by, bx = int(yy[i]), int(xx[i])
        main = cc == cc[by, bx]
    geo = geodesic(main, (by, bx))
    cs, _ = cv2.findContours(main.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0]                           # (x, y), 경계 픽셀 = 마스크 안
    nc = len(c)
    if nc < 30:
        return []
    s = _smooth_wrap(geo[c[:, 1], c[:, 0]], max(1.0, TIP_SMOOTH_CM * ppc))
    pv = peaks_valleys(s, TIP_PROM_CM * ppc)
    if not pv:
        return []
    gx, gy = c[:, 0] + x0, c[:, 1] + y0
    free = (gx > TIP_EDGE_PX) & (gx < W - 1 - TIP_EDGE_PX) & (gy > TIP_EDGE_PX) & (gy < H - 1 - TIP_EDGE_PX)
    if near is not None and k is not None:
        from .plant import NO_LABEL
        mx, mn = near
        a, b = mx[gy, gx], mn[gy, gx]
        free &= ~(((a > 0) & (a != k)) | ((b < NO_LABEL) & (b != k)))
    out = []
    depth = TIP_DEPTH_CM * ppc
    for i, (p, vr) in enumerate(pv):
        vl = pv[i - 1][1]
        reach = s[p] - max(s[vl], s[vr])
        tip_free = bool(free[np.arange(p - TIP_EDGE_PX, p + TIP_EDGE_PX + 1) % nc].all())
        g_tip = geo[c[p, 1], c[p, 0]]
        _, lab = cv2.connectedComponents((np.isfinite(geo) & (geo >= g_tip - depth)).astype(np.uint8), connectivity=8)
        width = float((lab == lab[c[p, 1], c[p, 0]]).sum() / ppc ** 2 / TIP_DEPTH_CM)
        seg = _seg(nc, vl, vr)
        out.append({"x": float(gx[p]), "y": float(gy[p]), "reach": float(reach / ppc), "width": width,
                    "free": tip_free, "seg": (gx[seg], gy[seg])})
    return out


def tip_summary(tips):
    """식물 값: n_tips = 맞닿지 않은 잎 끝 개수. tip_reach·tip_width = 그중 바깥쪽 다 자란 잎
    (튀어나온 길이가 가장 긴 잎 끝의 TIP_OUTER 이상)의 중앙값 — 큰 잎 사이로 새로 나온 어린 잎 끝이 섞여
    값이 튀지 않게 (같은 나이의 잎끼리 비교)."""
    t = [d for d in tips if d["free"]]
    n = len(t)
    if t:
        top = max(d["reach"] for d in t)
        t = [d for d in t if d["reach"] >= TIP_OUTER * top]

    def med(key):
        v = np.array([d[key] for d in t], float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    return {"n_tips": n, "tip_reach": med("reach"), "tip_width": med("width")}
