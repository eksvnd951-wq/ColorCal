"""잎 위 포화 픽셀 복원 (RAW).

센서가 포화되면 그 채널은 '포화 수준 이상'이라는 것만 안다. 잎은 초록 채널이 먼저 포화되고 빨강·파랑은 살아 있는 경우가
많다(TG-7 2026-11 14장: 잎 위 포화 픽셀의 64–100%가 초록만 포화). 이런 픽셀은 남은 채널과 주변 잎의 색으로 날아간
채널을 계산해 되살린다. 포기 안에서는 색이 고르다는 가정이다.

이색 반사 모델(Shafer 1985): 픽셀 = m × 잎 색 c + s × 빛의 색 w (카메라 RGB).
  - 잎 색 c: 반경 RADIUS_CM 안의 포화 안 된 잎 픽셀 평균 색.
  - 빛의 색 w: 보정 모델로 흰색이 되는 카메라 RGB = 차트가 본 빛의 색 (반사광은 빛의 색 그대로).
  - 남은 채널이 둘이면 반사광 s를 풀고(음수면 0), 잡음을 줄이려 주변 후보 픽셀끼리 고르게 한 뒤 잎 밝기 m을 맞춘다.
    남은 채널이 하나면 주변에서 고르게 한 s를 쓰고, 주변에 풀린 픽셀이 없으면 되살리지 않는다.
  - 하얀 픽셀(펄라이트·라벨·반사광 덩어리): 남은 채널의 대부분(WHITE_FRAC 이상)이 빛의 색이면 잎 색을 섞지 않고
    빛의 색 그대로 되살린다(잎 색이 섞이면 흰 알갱이가 누렇게 됨).
  - 날아간 채널 = m·c + s·w. 포화됐다는 것은 원래 값이 그 이상이었다는 뜻이라 관측값보다 작게 두지 않는다.
    계산값이 관측값보다 많이 작으면(가정이 안 맞는 픽셀) 되살리지 않는다.
세 채널이 모두 포화된 픽셀(반사광 덩어리 한가운데)은 알 수 없어 그대로 둔다.

되살린 픽셀은 면적과 저장 그림에 쓴다. 색 지표는 센서가 직접 잰 픽셀로만 낸다 (plant.plant_metrics) — 햇빛 사진에서
되살린 색이 잰 픽셀보다 노랗게 치우쳤기 때문 (TG-7 11/05 12시 색상각 83° 대 87°).

보기용 채우기 (색 지표에는 안 씀 — 지표에서는 '색을 모르는 픽셀'로 남긴다):
  - fill_from: 둘레의 60% 이상이 잎인 채 아직 하얀 덩어리(세 채널 포화, 반사광뿐)와, 그 둘레 2 px 중 반짝임에 번져
    그 자리 잎 색보다 밝은 픽셀(HALO)을 바로 옆 잎 색으로 채운다 (반짝임 점이 주변보다 연하게 남지 않게).
  - neutral: 잎이 아닌 포화 픽셀(펄라이트·흙과 트레이의 반짝임)은 센서 값과 맞는 색 중 가장 무채색에 가까운 색으로.
    TG-7 14장에서 이런 픽셀의 89–100%가 한두 채널만 포화 → 순백 대신 실제 밝기·색(밝은 베이지·회색)으로 보인다.
  - defringe: 밝은 알갱이 둘레의 보라·분홍 번짐(렌즈 색수차)을 무채색 쪽으로.
"""
import cv2
import numpy as np

RADIUS_CM = 1.0     # 잎 색을 빌려 올 반경
BLOB_CM2 = 0.5      # 잎에 붙지 않은 포화 덩어리는 이보다 크고 식물 가까이(PLANT_REACH_CM) 있을 때만 되살림(잎 전체 포화)
PLANT_CM2 = 0.1     # 잎(+잎에 붙은 포화)이 이 이상인 덩어리를 포기로 봄 (바닥 매트의 작은 초록 점은 빼려고)
PLANT_REACH_CM = 1.0 # 포기에서 이 안에 있는 큰 포화 덩어리만 되살림. 포기 전체가 포화돼도 남은 잎 조각이 이 안에 있음
MIN_SRC = 30        # 창 안 잎 픽셀이 이보다 적으면 창을 3배·9배로, 그래도 모자라면 사진 전체 잎 평균
S_WIN = 5           # 반사광 s를 고르게 할 창 (픽셀)
COND = 0.05         # 남은 두 채널에서 잎 색과 빛의 색이 이보다 비슷하면 반사광을 따로 풀지 않음
REJECT = 0.8        # 계산한 값이 관측(포화)값의 이 비율보다 작으면 가정이 안 맞는 픽셀 → 되살리지 않음
WHITE_FRAC = 0.65   # 남은 채널에서 빛의 색(반사광) 몫이 이 이상이면 하얀 픽셀 → 잎 색을 섞지 않음
CAP = 8.0           # 되살린 값 상한 (포화 수준의 8배 = 3단)
FILL_CM = 0.08      # 잎 위 흰 덩어리(반짝임)를 채울 때 가장 좁은 흐림 반경 (바로 옆 잎 색, 멀면 4·16배로 넓힘).
                    # 0.3 cm로 넓게 섞으면 햇빛 든 밝은 잎 색이 섞여 주변보다 연한 점으로 보였다
FILL_ENCLOSED = 0.6 # 둘레의 이 비율 이상이 잎이어야 잎 색으로 채움 (잎 가장자리에 닿은 펄라이트는 채우지 않음)
HALO = 1.05         # 반짝임 둘레 2 px 안에서 그 자리 잎 색(채울 색)보다 이 배 넘게 밝으면 번진 테두리 → 함께 채움
FRINGE_CM = 0.08    # 포화·아주 밝은 픽셀에서 이 거리 안의 보라·분홍 픽셀은 렌즈 색번짐으로 봄
FRINGE_BRIGHT = 0.7 # 카메라 값(1 = 포화)이 이 이상인 채널이 있으면 '아주 밝은 픽셀' (포화 직전 알갱이도 번짐을 만듦)
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def model_white(model, info=None):
    """보정 모델로 흰색(1,1,1)이 되는 카메라 RGB = 빛의 색 (합이 1). 선형·wb 모델이 아니면 카메라 화이트밸런스."""
    w = None
    try:
        if model.kind == "wb":
            w = 1 / np.asarray(model.W, float)
        elif model.kind == "linear":
            w = np.linalg.solve(np.asarray(model.W, float).T, np.ones(3))   # lin @ W = (1,1,1)
    except (np.linalg.LinAlgError, ValueError):
        w = None
    if w is None or not np.all(np.isfinite(w)) or (w <= 0).any():
        w = 1 / np.asarray(info["wb"], float)[:3] if info is not None else np.ones(3)
    return w / w.sum()


def local_color(lin, src, radius):
    """src 픽셀만으로 낸 주변 평균 색 (H,W,3). 창 안 src가 모자라면 창을 3배, 9배(포기와 이웃)로, 그래도 없으면 전체 평균."""
    srcf = np.asarray(src, np.float32)
    lin = np.asarray(lin, np.float32)
    out = np.full(lin.shape, np.nan, np.float32)
    for r in (radius, 3 * radius, 9 * radius):
        k = (2 * r + 1, 2 * r + 1)
        n = cv2.boxFilter(srcf, -1, k, normalize=False)
        s = cv2.boxFilter(lin * srcf[..., None], -1, k, normalize=False)
        todo = (n >= MIN_SRC) & np.isnan(out[..., 0])
        out[todo] = s[todo] / n[todo][:, None]
    rest = np.isnan(out[..., 0])
    if rest.any() and srcf.any():
        out[rest] = lin[srcf > 0].mean(0)
    return out


def recover(lin, clip3, src, target, illum, radius):
    """lin: 선형 카메라 RGB (H,W,3), 1 = 포화 수준. clip3: 채널별 포화 (H,W,3). src: 색을 빌려 올 잎 픽셀(포화 없음).
    target: 되살릴 후보(잎 위 포화 덩어리). illum: 빛의 색 (카메라 RGB). radius: 잎 색 반경 (픽셀).
    → (되살린 값을 넣은 lin 복사본, 되살린 픽셀 마스크)."""
    lin = np.asarray(lin, np.float32)
    clip3 = np.asarray(clip3, bool)
    out = lin.copy()
    nclip = clip3.sum(-1)
    cand = np.asarray(target, bool) & (nclip >= 1) & (nclip <= 2)
    if not cand.any() or not np.asarray(src, bool).any():
        return out, np.zeros(cand.shape, bool)
    col = local_color(lin, src, max(2, int(round(radius))))
    ys, xs = np.nonzero(cand)
    x, cl = lin[ys, xs].astype(np.float64), clip3[ys, xs]
    valid = ~cl
    c = np.clip(col[ys, xs].astype(np.float64), 1e-4, None)
    c /= c.sum(1, keepdims=True)
    w = np.clip(np.asarray(illum, np.float64), 1e-4, None)
    w = w / w.sum()

    # 1) 남은 채널이 둘(i, j)이면 반사광 s를 푼다: x_i = m c_i + s w_i, x_j = m c_j + s w_j
    two = valid.sum(1) == 2
    order = np.argsort(cl, axis=1, kind="stable")        # 남은 채널이 앞
    ar = np.arange(len(x))
    i, j = order[:, 0], order[:, 1]
    ci, cj, xi, xj, wi, wj = c[ar, i], c[ar, j], x[ar, i], x[ar, j], w[i], w[j]
    det = ci * wj - cj * wi
    well = two & (np.abs(det) > COND * (np.abs(ci * wj) + np.abs(cj * wi)))
    with np.errstate(divide="ignore", invalid="ignore"):
        m_raw = np.where(well, (xi * wj - xj * wi) / det, np.nan)
        s_raw = np.where(well, (ci * xj - cj * xi) / det, np.nan)
        spec = np.clip(s_raw, 0, None) * (wi + wj) / np.maximum(xi + xj, 1e-9)    # 남은 채널 중 반사광 몫
    white_own = np.where(well, (spec >= WHITE_FRAC) | (m_raw <= 0), False)
    s_raw = np.clip(s_raw, 0, None)                      # 반사광은 음수가 될 수 없음

    # 2) s와 '하얀 픽셀' 여부를 주변 후보끼리 고르게 (한 픽셀에서 푼 값은 잡음이 큼)
    S, N, Wh = (np.zeros(cand.shape, np.float32) for _ in range(3))
    ok = np.isfinite(s_raw)
    S[ys[ok], xs[ok]] = s_raw[ok]
    N[ys[ok], xs[ok]] = 1
    Wh[ys[ok], xs[ok]] = white_own[ok]
    S, N, Wh = (cv2.boxFilter(a, -1, (S_WIN, S_WIN), normalize=False) for a in (S, N, Wh))
    n_near = N[ys, xs]
    s = np.where(n_near > 0, S[ys, xs] / np.maximum(n_near, 1), 0.0)
    white = np.where(well, white_own, Wh[ys, xs] > 0.5 * n_near)

    # 3) 잎 밝기 m: 남은 채널에서 반사광을 빼고 잎 색에 최소제곱으로 맞춤. 하얀 픽셀은 빛의 색만으로 맞춤
    r = (x - s[:, None] * w) * valid
    m = np.clip((r * c).sum(1) / np.maximum((c * c * valid).sum(1), 1e-12), 0, None)
    s_w = (x * w * valid).sum(1) / np.maximum((w * w * valid).sum(1), 1e-12)
    m, s = np.where(white, 0.0, m), np.where(white, s_w, s)
    est = np.clip(m[:, None] * c + s[:, None] * w, None, CAP)
    good = ~(cl & (est < REJECT * x)).any(1) & (two | (n_near > 0))   # 채널 하나만 남으면 주변 정보가 있어야
    new = np.where(cl, np.maximum(est, x), x)
    out[ys[good], xs[good]] = new[good].astype(np.float32)
    done = np.zeros(cand.shape, bool)
    done[ys[good], xs[good]] = True
    return out, done


def smooth_color(lin, src, sigma):
    """src 픽셀의 색을 부드럽게 퍼뜨린 그림 (H,W,3): 여러 크기의 정규화 합성곱을 가까운 것 우선으로 섞는다.
    가까이에 src가 있으면 그 색, 멀면 점점 넓은 범위의 평균 — 단계 없이 이어져 채운 자리에 경계선이 안 생긴다."""
    lin = np.asarray(lin, np.float32)
    m = np.asarray(src, np.float32)
    h, w = m.shape
    num, den = np.zeros(lin.shape, np.float32), np.zeros(m.shape, np.float32)
    for k, sig in enumerate((sigma, 4 * sigma, 16 * sigma)):
        f = max(1, int(sig / 4))                                   # 줄여서 흐린 뒤 키움 (넓은 흐림도 빠름)
        size = (max(1, w // f), max(1, h // f))
        xs = cv2.GaussianBlur(cv2.resize(lin * m[..., None], size, interpolation=cv2.INTER_AREA), (0, 0), sig / f)
        ms = cv2.GaussianBlur(cv2.resize(m, size, interpolation=cv2.INTER_AREA), (0, 0), sig / f)
        lam = np.float32(1e-3 ** k)                                # 좁은 범위가 있으면 그것이 이김
        num += lam * cv2.resize(xs, (w, h), interpolation=cv2.INTER_LINEAR)
        den += lam * cv2.resize(ms, (w, h), interpolation=cv2.INTER_LINEAR)
    out = num / np.maximum(den, 1e-12)[..., None]
    far = den < 1e-9
    if far.any():
        out[far] = lin[m > 0].mean(0)
    return out


def fill_from(lin, fill, src, sigma):
    """fill 픽셀을 src 픽셀(잎)의 색으로 부드럽게 채운 lin 복사본 (보기용)."""
    out = np.asarray(lin, np.float32).copy()
    fill = np.asarray(fill, bool)
    if fill.any() and np.asarray(src, bool).any():
        out[fill] = smooth_color(out, src, max(1.0, float(sigma)))[fill]
    return out


def defringe(cor_lin, lin, clip3, ppc=None, exclude=None):
    """보라 번짐 지우기 (보기용) → (바꿀 픽셀 마스크, 그 픽셀의 새 보정 선형값).
    밝은 펄라이트·반사 둘레에 렌즈 색수차로 빨강·파랑이 초록보다 넓게 번져 분홍·보라 점이 생긴다 (TG-7 11/05 12시:
    분홍 픽셀은 포화되지 않은 픽셀이고 64%가 포화 픽셀 3 px 안, 나머지는 포화 직전의 밝은 알갱이 둘레).
    카메라 JPG는 카메라가 지우지만 RAW 경로에는 그 처리가 없다. 밝은 픽셀 근처에서 보정 후 빨강·파랑이 둘 다 초록보다
    큰 만큼만 같은 밝기의 무채색 쪽으로 옮기므로 잎(초록)·흙(빨강 > 초록 > 파랑)은 바뀌지 않는다."""
    cor = np.asarray(cor_lin, np.float32)
    cl = np.asarray(clip3, bool).any(-1)
    bright = cl | (np.asarray(lin, np.float32).max(-1) >= FRINGE_BRIGHT)
    r = max(1, int(round(FRINGE_CM * ppc))) if ppc is not None and np.isfinite(ppc) and ppc > 0 else 2
    near = cv2.dilate(bright.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    near &= ~cl
    if exclude is not None:
        near &= ~np.asarray(exclude, bool)
    y = cor @ LUM
    excess = np.minimum(cor[..., 0], cor[..., 2]) - cor[..., 1]               # 보라 성분
    w = np.where(near, np.clip(excess / np.maximum(0.15 * y, 1e-6), 0, 1), 0)
    m = w > 0
    return m, (1 - w[m, None]) * cor[m] + w[m, None] * y[m, None]


def neutral(lin, clip3, todo, model):
    """todo 중 한두 채널만 포화된 픽셀(펄라이트·반짝임): 센서 값과 맞는 색 중 보정 후 가장 무채색에 가까운 것으로 채운
    lin 복사본과 그 마스크. 포화된 채널은 관측값(포화 수준) 이상이라는 조건만 지킨다.
    예) 빨강·초록 포화, 파랑 0.93 → 무채색이라면 빨강이 0.74여야 하지만 실제로는 1 이상 = 따뜻한 흰색(베이지).
    이때 초록만 무채색 기준으로 채우면 분홍이 되므로, 두 채널을 함께 정해 색이 가장 옅은 값을 고른다."""
    out = np.asarray(lin, np.float32).copy()
    cl = np.asarray(clip3, bool)
    m = np.asarray(todo, bool) & cl.any(-1) & ~cl.all(-1)
    if not m.any():
        return out, m
    W = np.asarray(model.apply_lin(np.eye(3)), np.float64)        # 카메라 채널 → 보정 선형 RGB (선형 모델이면 그대로)
    Q = W @ (np.eye(3) - 1 / 3)                                    # 채널별로 더해지는 '색' 성분 (무채색 성분 뺌)
    x, c = out[m].astype(np.float64), cl[m]
    pat = c @ np.array([4, 2, 1])
    est = x.copy()
    for p in np.unique(pat):
        rows = pat == p
        j = np.flatnonzero([(p >> (2 - i)) & 1 for i in range(3)])            # 포화된 채널
        xv = x[rows] * ~c[rows]
        b = xv @ Q                                                              # 남은 채널이 만드는 색
        lb = x[rows][:, j]
        A = Q[j]                                                                # (k,3)
        cands = []
        if len(j) == 1:
            u = np.maximum(-(b @ A[0]) / (A[0] @ A[0]), lb[:, 0])[:, None]
            cands.append(u)
        else:
            G = A @ A.T
            u = -np.linalg.solve(G, (b @ A.T).T).T                              # 제약 없는 최소
            ok = (u >= lb).all(1, keepdims=True)
            cands.append(np.where(ok, u, np.nan))
            for a, o in ((0, 1), (1, 0)):                                       # 한 채널을 포화 수준에 고정
                uo = np.maximum(-((b + lb[:, [a]] * A[a]) @ A[o]) / (A[o] @ A[o]), lb[:, o])
                cu = np.empty_like(u)
                cu[:, a], cu[:, o] = lb[:, a], uo
                cands.append(cu)
            cands.append(lb.copy())
        best, cost = cands[0], np.full(len(b), np.inf)
        for cu in cands:
            r = np.where(np.isnan(cu).any(1), np.inf, (((b + np.nan_to_num(cu) @ A) ** 2).sum(1)))
            take = r < cost
            best = np.where(take[:, None], cu, best)
            cost = np.minimum(r, cost)
        e = est[rows]
        e[:, j] = np.minimum(best, CAP)
        est[rows] = e
    out[m] = est.astype(np.float32)
    return out, m
