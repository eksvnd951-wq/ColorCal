"""색 보정 모델 (선형광 sRGB 공간에서 측정값 → 기준값 최소제곱 맞춤).

모델은 colour-science 라이브러리의 분류를 따른다.
  wb        중성 패치로 채널별 이득만 (화이트밸런스 + 노출)
  linear    3×3 행렬                    (Cheung 2004, 3항)
  affine    3×4 행렬 (오프셋 = 플레어)   (Cheung 2004, 4항)
  rootpoly2 루트-다항식 2차, 6항         (Finlayson 2015, 노출이 변해도 일관)
  poly2     2차 다항식, 10항             (Cheung 2004 / Vandermonde 계열, 과적합 주의)
  joint     폴더 전체에 카메라 행렬(3×3) 하나 + 사진마다 채널 이득 (고정 카메라 RAW용)

joint는 '카메라는 그대로이고 빛만 바뀐다'는 가정을 그대로 쓴다. 사진마다 바뀌는 값은 빛의 세기와 색(이득 3개)뿐이라,
노출 과다로 밝은 칸이 여럿 포화된 사진도 남은 칸 몇 개로 보정할 수 있다. 행렬은 모든 사진의 칸을 모아 맞춘다.

RAW에서는 포화된 칸도 버리지 않는다 (fit_joint_filled). 칸 안에서 날아간 채널은 '관측값 이상'인 미지수로 두고,
[살아 있는 채널 + 기준색으로 날아간 채널 채우기 → 행렬·이득 맞추기]를 번갈아 반복한다. 사진마다 차트 안 빛 기울기
(칸 위치에 따라 1 + a·열 + b·행)도 같이 맞춰, 차트 한쪽만 그늘진 사진이 행렬·이득을 끌고 가지 않게 한다.
기울기는 맞춤에만 쓰고 사진 보정(식물)에는 차트 가운데의 빛(이득)만 쓴다.
"""
import itertools
from dataclasses import dataclass

import numpy as np

from . import reference as ref
from .color import delta_e_2000, linear_srgb_to_lab_d50, linear_to_srgb, srgb_to_lab_d50, srgb_to_linear

MODELS = {
    "wb": "그레이 화이트밸런스 (채널별 이득)",
    "linear": "선형 3×3 행렬",
    "affine": "아핀 3×4 (오프셋 포함)",
    "rootpoly2": "루트-다항식 2차 (Finlayson 2015)",
    "poly2": "2차 다항식 (과적합 주의)",
    "joint": "카메라 행렬 하나 + 사진별 이득 (고정 카메라)",
}
PER_FRAME = ["wb", "linear", "affine", "rootpoly2", "poly2"]     # 사진 한 장으로 맞추는 모델 (joint는 폴더 전체)
SIMPLICITY = ["wb", "joint", "linear", "affine", "rootpoly2", "poly2"]   # 성능이 비슷하면 앞쪽(단순한) 모델 선택
# 자동 선택 후보. poly2는 24칸 LOOCV는 좋아도 차트 밖 색(하이라이트, 진한 잎)에서 튈 수 있어 수동 선택만 허용
AUTO_CANDIDATES = ["wb", "joint", "linear", "affine", "rootpoly2"]
JOINT_MIN = 3       # joint에서 이득을 맞추려면 사진마다 포화되지 않은 칸이 이만큼 있어야 함
CLIP_MAX = 0.2      # 포화 픽셀이 이 비율을 넘는 칸은 맞춤에서 제외
RIDGE = 1e-6
CENSOR = 0.01       # RAW: 칸 안에서 포화 픽셀이 이 비율을 넘는 채널은 값 대신 '관측값 이상'(채울 미지수)으로 둔다
GRAD_RIDGE = 1.0    # 차트 안 빛 기울기를 0 쪽으로 당기는 세기 (칸이 적은 사진에서 튀지 않게)
REFINE_ITERS = 300  # 초록이 거의 다 포화된 사진은 이득이 천천히 수렴함 (TG-7: 300회면 끝까지 돌린 값과 0.1% 이내)


def features(lin, kind):
    lin = np.asarray(lin, dtype=np.float64)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    if kind == "linear":
        return lin
    if kind == "affine":
        return np.stack([r, g, b, np.ones_like(r)], -1)
    if kind == "rootpoly2":
        p = np.clip(lin, 0, None)
        pr, pg, pb = p[..., 0], p[..., 1], p[..., 2]
        return np.stack([r, g, b, np.sqrt(pr * pg), np.sqrt(pg * pb), np.sqrt(pr * pb)], -1)
    if kind == "poly2":
        return np.stack([r, g, b, r * g, g * b, r * b, r * r, g * g, b * b, np.ones_like(r)], -1)
    raise ValueError(kind)


@dataclass
class Model:
    kind: str
    W: np.ndarray            # wb: (3,) 이득, 나머지: (k,3) 행렬
    cell_light: np.ndarray = None   # joint(RAW): 차트 칸 자리별 빛 (24,), 가운데 = 1. 보정에는 쓰지 않음(차트 그림 채우기용)

    def apply_lin(self, lin):
        if self.kind == "wb":
            return np.asarray(lin) * self.W
        return features(lin, self.kind) @ self.W

    def apply_srgb(self, rgb01, chunk=2_000_000):
        """sRGB 0–1 이미지(H,W,3) 또는 (N,3) → 보정된 sRGB 0–1."""
        rgb01 = np.asarray(rgb01)
        flat = rgb01.reshape(-1, 3)
        out = np.empty(flat.shape, dtype=np.float32)
        for i in range(0, len(flat), chunk):
            out[i:i + chunk] = linear_to_srgb(self.apply_lin(srgb_to_linear(flat[i:i + chunk])))
        return out.reshape(rgb01.shape)

    def gains(self):
        """회색 1.0이 출력에서 얼마가 되는지로 본 채널별 유효 이득."""
        return np.asarray(self.apply_lin(np.array([[0.18, 0.18, 0.18]]))).ravel() / 0.18


def valid_mask(clip):
    return np.asarray(clip) < CLIP_MAX


def fit(rgb, clip, kind, exclude=None):
    lin = srgb_to_linear(rgb)
    ok = valid_mask(clip).copy()
    if exclude is not None:
        ok[exclude] = False
    if kind == "wb":
        m = ok & ref.NEUTRAL
        g = (lin[m] * ref.REF_LIN[m]).sum(0) / np.maximum((lin[m] ** 2).sum(0), 1e-12)
        return Model(kind, g)
    F = features(lin, kind)
    A = F[ok]
    W = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ ref.REF_LIN[ok])
    return Model(kind, W)


def delta_e(rgb_lin, idx=slice(None)):
    """보정된 선형 sRGB와 기준 Lab(D50)의 ΔE00. idx로 비교할 칸을 고른다."""
    return delta_e_2000(linear_srgb_to_lab_d50(rgb_lin), ref.REF_LAB[idx])


def evaluate(rgb, clip, kind):
    """보정 전·후(학습) ΔE00과 LOOCV ΔE00(한 칸씩 빼고 맞춘 뒤 그 칸 예측 = 실제 성능)."""
    ok = valid_mask(clip)
    model = fit(rgb, clip, kind)
    de_before = delta_e_2000(srgb_to_lab_d50(rgb), ref.REF_LAB)
    de_after = delta_e(model.apply_lin(srgb_to_linear(rgb)))
    de_loo = np.full(len(rgb), np.nan)
    lin = srgb_to_linear(rgb)
    for i in np.flatnonzero(ok):
        m = fit(rgb, clip, kind, exclude=i)
        de_loo[i] = delta_e(m.apply_lin(lin[i:i + 1]), slice(i, i + 1))[0]
    return model, de_before, de_after, de_loo


def fit_joint(rgbs, clips, exclude=None, iters=40):
    """고정 카메라: 기준 ≈ (측정 ∘ g_f) @ M. 모든 사진에 행렬 M(3×3) 하나, 사진마다 이득 g_f(3).
    교대 최소제곱. 이득은 사진들의 기하평균이 1이 되게 맞춘다(M과 g 사이 배율을 정하려고).
    → (M, G (n,3)). 맞출 칸이 JOINT_MIN개보다 적은 사진의 이득은 nan."""
    lins = [srgb_to_linear(r) for r in rgbs]
    oks = [valid_mask(c) for c in clips]
    if exclude is not None:
        for ok in oks:
            ok[exclude] = False
    use = np.array([ok.sum() >= JOINT_MIN for ok in oks])
    G = np.full((len(lins), 3), np.nan)
    for f in np.flatnonzero(use):                    # 처음 이득: 포화 안 된 칸 전체의 채널별 비
        ok = oks[f]
        G[f] = (ref.REF_LIN[ok] * lins[f][ok]).sum(0) / np.maximum((lins[f][ok] ** 2).sum(0), 1e-12)
    M = np.eye(3)
    for _ in range(iters):
        X = np.vstack([lins[f][oks[f]] * G[f] for f in np.flatnonzero(use)])
        Y = np.vstack([ref.REF_LIN[oks[f]] for f in np.flatnonzero(use)])
        M = np.linalg.solve(X.T @ X + RIDGE * np.eye(3), X.T @ Y)
        for f in np.flatnonzero(use):
            L = lins[f][oks[f]]
            A = np.concatenate([(p[:, None] * M).T for p in L])      # 칸마다 (3,3): 예측 = A @ g
            G[f] = np.linalg.lstsq(A, ref.REF_LIN[oks[f]].ravel(), rcond=None)[0]
        d = np.exp(np.nanmean(np.log(np.clip(G[use], 1e-9, None)), axis=0))
        G, M = G / d, d[:, None] * M
    return M, G


def cell_xy():
    """칸 자리 (열, 행), 차트 가운데 = 0. reference.NAMES 순서."""
    p = np.arange(len(ref.NAMES))
    return p % ref.COLS - (ref.COLS - 1) / 2, p // ref.COLS - (ref.ROWS - 1) / 2


def _censor_groups(cens):
    """날아간 채널 모양이 같은 칸끼리 → [(칸 번호들, 날아간 채널, 살아 있는 채널)]."""
    out = []
    for pat in {tuple(p) for p in cens[cens.any(1)]}:
        idx = np.flatnonzero((cens == np.array(pat)).all(1))
        out.append((idx, [k for k in range(3) if pat[k]], [k for k in range(3) if not pat[k]]))
    return out


def fill_channels(c_obs, groups, g, M, target):
    """칸마다 날아간 채널 z ≥ 관측값을, (c ∘ g) @ M 이 target에 가장 가깝게 채운다 (살아 있는 채널은 그대로).
    변수 3개 이하의 하한 제약 최소제곱이라, 어느 채널이 하한에 붙는지 모두 따져 가장 작은 것을 고른다."""
    c = c_obs.copy()
    B = g[:, :, None] * M[None]                                   # (n,3,3): 예측 = c @ B
    for idx, C, K in groups:
        base = (c_obs[idx][:, K, None] * B[idx][:, K, :]).sum(1) - target[idx] if K else -target[idx]
        A, lb = B[idx][:, C, :], c_obs[idx][:, C]
        best, bestz = np.full(len(idx), np.inf), lb.copy()
        for nf in range(len(C) + 1):
            for F in map(list, itertools.combinations(range(len(C)), nf)):
                z = lb.copy()
                if F:
                    fx = [j for j in range(len(C)) if j not in F]
                    b2 = base + (lb[:, fx, None] * A[:, fx, :]).sum(1) if fx else base
                    AF = A[:, F, :]
                    z[:, F] = np.linalg.solve(AF @ AF.transpose(0, 2, 1) + 1e-12 * np.eye(len(F)),
                                              -(AF @ b2[:, :, None]))[..., 0]
                obj = ((base + (z[:, :, None] * A).sum(1)) ** 2).sum(1)
                upd = (z >= lb - 1e-12).all(1) & (obj < best)
                best[upd], bestz[upd] = obj[upd], z[upd]
        cc = c[idx]
        cc[:, C] = bestz
        c[idx] = cc
    return c


def fit_joint_filled(rgbs, clips, chans, exclude=None, iters=REFINE_ITERS):
    """포화 칸의 살아 있는 채널까지 쓰는 joint 맞춤 → (M, G, AB).
    chans[f]: 칸·채널별 포화 픽셀 비율 (24,3) (RAW). None인 사진은 완전 정상 칸만 쓴다.
      1. 완전 정상 칸만으로 fit_joint → 시작값.
      2. 반복: 날아간 채널 채우기 → 행렬 M → 다시 채우기 → 사진별 이득 G → 사진별 차트 안 빛 기울기 AB.
         칸 p의 목표 = 기준색 × (1 + a·열 + b·행). 이득은 차트 가운데의 빛.
    살아 있는 채널 값이 3·JOINT_MIN개보다 적은 사진의 이득은 nan."""
    M, G = fit_joint(rgbs, clips, exclude=exclude)
    n = len(rgbs)
    AB = np.zeros((n, 2))
    x, y = cell_xy()
    rows = []                                                     # (사진, 칸, 관측값, 날아간 채널)
    for f, (rgb, cl, ch) in enumerate(zip(rgbs, clips, chans)):
        lin = srgb_to_linear(rgb)
        if ch is None:
            keep, cens = valid_mask(cl).copy(), np.zeros((len(lin), 3), bool)
        else:
            keep, cens = np.ones(len(lin), bool), np.asarray(ch) > CENSOR
        if exclude is not None:
            keep[exclude] = False
        rows += [(f, p, lin[p], cens[p]) for p in np.flatnonzero(keep)]
    if not rows:
        return M, G, AB
    fidx = np.array([r[0] for r in rows])
    use = np.bincount(fidx, weights=[(~r[3]).sum() for r in rows], minlength=n) >= 3 * JOINT_MIN
    sel = use[fidx]
    if not sel.any():
        return M, np.full((n, 3), np.nan), AB
    fidx = fidx[sel]
    pidx = np.array([r[1] for r in rows])[sel]
    c_obs = np.array([r[2] for r in rows], np.float64)[sel]
    cens = np.array([r[3] for r in rows])[sel]
    r0, px, py = ref.REF_LIN[pidx], x[pidx], y[pidx]
    groups = _censor_groups(cens)
    Minv = np.linalg.pinv(M)
    for f in np.flatnonzero(use & np.isnan(G).any(1)):           # 완전 정상 칸이 모자라던 사진: 살아 있는 채널로 시작 이득
        m, v = fidx == f, ~cens[fidx == f]
        num = ((r0[m] @ Minv) * c_obs[m] * v).sum(0)
        den = (c_obs[m] ** 2 * v).sum(0)
        G[f] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    G[use] = np.where(np.isnan(G[use]), np.nanmedian(G[use], 0), G[use])
    G[~use] = np.nan
    for _ in range(iters):
        M_old, G_old, AB_old = M.copy(), G.copy(), AB.copy()
        tgt = r0 * (1 + AB[fidx, 0] * px + AB[fidx, 1] * py)[:, None]
        g = G[fidx]
        c = fill_channels(c_obs, groups, g, M, tgt)
        X = c * g
        M = np.linalg.solve(X.T @ X + RIDGE * np.eye(3), X.T @ tgt)
        c = fill_channels(c_obs, groups, g, M, tgt)
        for f in np.flatnonzero(use):
            m = fidx == f
            A = (c[m][:, :, None] * M[None]).transpose(0, 2, 1).reshape(-1, 3)    # 칸마다 (3,3): 예측 = A @ g
            G[f] = np.linalg.lstsq(A, tgt[m].ravel(), rcond=None)[0]
        e = (fill_channels(c_obs, groups, G[fidx], M, tgt) * G[fidx]) @ M - r0  # 예측 − 기준 ≈ (a·열 + b·행) × 기준
        for f in np.flatnonzero(use):
            m = fidx == f
            D = np.stack([(px[m][:, None] * r0[m]).ravel(), (py[m][:, None] * r0[m]).ravel()], 1)
            AB[f] = np.linalg.solve(D.T @ D + GRAD_RIDGE * np.eye(2), D.T @ e[m].ravel())
        d = np.exp(np.mean(np.log(np.clip(G[use], 1e-9, None)), axis=0))
        G, M = G / d, d[:, None] * M
        if max(np.abs(M - M_old).max(), np.nanmax(np.abs(G - G_old)), np.abs(AB - AB_old).max()) < 1e-10:
            break
    return M, G, AB


def joint_models(M, G, AB=None):
    """폴더 맞춤 → 사진별 Model(linear). 이득이 nan인 사진은 None. AB(차트 안 빛 기울기)는 cell_light로 붙인다."""
    x, y = cell_xy()
    return [None if np.isnan(g).any() else
            Model("linear", g[:, None] * M, None if AB is None else 1 + AB[f, 0] * x + AB[f, 1] * y)
            for f, g in enumerate(G)]


def evaluate_joint(rgbs, clips, chans=None):
    """joint의 사진별 Model, 보정 후 ΔE00, LOOCV ΔE00(한 칸을 모든 사진에서 빼고 맞춘 뒤 그 칸 예측), 카메라 행렬 M.
    chans(RAW 칸·채널별 포화 비율)를 주면 포화 칸의 살아 있는 채널과 차트 안 빛 기울기까지 쓴다 (fit_joint_filled).
    ΔE는 완전 정상 칸끼리 비교한다. 빛 기울기는 그 칸 자리의 빛으로 나눠 뺀다 (차트 그늘은 보정 오차가 아님)."""
    n = len(rgbs)

    def fit_all(exclude=None):
        if chans is None:
            return (*fit_joint(rgbs, clips, exclude=exclude), np.zeros((n, 2)))
        return fit_joint_filled(rgbs, clips, chans, exclude=exclude)

    M, G, AB = fit_all()
    models = joint_models(M, G, None if chans is None else AB)
    x, y = cell_xy()
    de_after, de_loo = np.full((n, len(ref.NAMES)), np.nan), np.full((n, len(ref.NAMES)), np.nan)
    lins = [srgb_to_linear(r) for r in rgbs]
    for f, m in enumerate(models):
        if m is not None:
            de_after[f] = delta_e(m.apply_lin(lins[f]) / (1 + AB[f, 0] * x + AB[f, 1] * y)[:, None])
    for i in range(len(ref.NAMES)):
        Mi, Gi, ABi = fit_all(i)
        for f, m in enumerate(joint_models(Mi, Gi)):
            if m is not None and valid_mask(clips[f])[i]:
                s = 1 + ABi[f, 0] * x[i] + ABi[f, 1] * y[i]
                de_loo[f, i] = delta_e(m.apply_lin(lins[f][i:i + 1]) / s, slice(i, i + 1))[0]
    return models, de_after, de_loo, M


def choose_model(loo_by_kind, tol=0.25):
    """프레임별 LOOCV 평균 ΔE00을 다시 평균한 값이 가장 낮은 모델. 차이가 tol 이내면 더 단순한 모델.
    중앙값이 아니라 평균이라, 대부분 사진에선 좋아도 몇 장에서 크게 틀리는 모델은 밀린다(시계열에선 그 몇 장이 튐)."""
    med = {k: float(np.nanmean(v)) for k, v in loo_by_kind.items()
           if len(v) and np.isfinite(v).any() and k in AUTO_CANDIDATES}
    best = min(med.values())
    for k in SIMPLICITY:
        if k in med and med[k] <= best + tol:
            return k, med
    return min(med, key=med.get), med
