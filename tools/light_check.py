"""햇빛·반사 보정 확인: 같은 식물의 면적·색이 시간대에 따라 얼마나 흔들리는지, 카메라 JPG와 RAW 보정을 비교한다.

  python tools/light_check.py "RAW 폴더" [--plants 6] [--out 출력폴더]

- 보정 전: 카메라 JPG를 그대로 분석 (초록 임계값 영역의 면적·L*a*b*·색상각).
- 보정 후: RAW(선형 센서 값) + 차트 보정(joint) + 반사 처리 (포화된 반사는 면적에 넣고 색에서 뺌, 색상각은 포화 안 된 픽셀).
같은 날 몇 시간 사이에는 식물이 거의 변하지 않으므로, 하루 안의 흔들림(표준편차)은 대부분 빛 때문이다.
보정이 잘 되면 이 값이 줄어야 한다.

식물 위치: 포화가 가장 적은 사진에서 큰 초록 덩어리 N개를 고르고, 다른 사진에서는 트레이가 움직인 만큼 옮겨 쓴다
(사진끼리 특징점을 맞춰 이동·회전을 구함. 차트는 트레이와 따로 움직일 수 있어 쓰지 않는다).
출력: light_check.png, light_check.csv (사진 × 식물 × 보정 전/후), light_check_plants.jpg (기준 사진의 식물 위치).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chartcal.color import srgb_to_lab_d50, srgb_to_linear  # noqa: E402
from chartcal.pipeline import Settings, analyze, corrected, finalize, frame_scale, load_rgb  # noqa: E402
from chartcal.plant import JPEG_WHITE, exg_mask, glare_on_leaf, hue_deg  # noqa: E402
from chartcal.report import AFTER, BEFORE, _setup_mpl  # noqa: E402

SIDE = 1200                     # 분석 크기 (긴 변 px)
EXG = 0.08
METRICS = [("area_cm2", "면적 (cm²)"), ("L", "밝기 L*"), ("b", "노랑–파랑 b*"), ("hue", "색상각 (°)")]


def measure(rgb, roi, clip, ppc, fill_glare, rec=None):
    """roi 안의 식물: 면적·L*a*b*(포화됐던 픽셀 뺌)·색상각·반사 비율·복원 비율.
    fill_glare=False면 예전 방식(초록 영역만). rec: RAW에서 되살린 포화 픽셀(잎 면적에 넣고, 색은 plant_metrics처럼
    센서가 직접 잰 픽셀로만)."""
    rec = np.zeros(clip.shape, bool) if rec is None else rec & roi
    green = exg_mask(rgb, EXG)
    sat = clip | rec                                   # 포화됐던 픽셀 (되살린 것 포함)
    known_bad = sat                                    # 색에서 뺄 곳: 포화됐던 픽셀 전부 (되살린 색은 짐작값)
    leaf = green & roi & ~clip
    mask = (leaf | glare_on_leaf(leaf, sat & roi, ppc)) if fill_glare else leaf
    one = np.ones((3, 3), np.uint8)
    if fill_glare:
        glare = cv2.dilate(sat.astype(np.uint8), one).astype(bool) & mask
        unknown = cv2.dilate(known_bad.astype(np.uint8), one).astype(bool) & mask
    else:
        glare = unknown = clip & mask
    clean = mask & ~unknown
    if clean.sum() < 50:
        return {}
    L, a, b = srgb_to_lab_d50(rgb[clean]).mean(0)
    return {"area_cm2": mask.sum() / ppc ** 2, "L": L, "a": a, "b": b,
            "hue": float(np.median(hue_deg(srgb_to_linear(rgb[mask & ~known_bad])))),
            "glare_frac": glare.sum() / mask.sum(), "recon_frac": (rec & green & mask).sum() / mask.sum()}


def plant_rois(rgb, clip, ppc, n, exclude):
    """큰 초록 덩어리 n개 → (중심 (n,2), 반지름 (n,))."""
    leaf = exg_mask(rgb, EXG) & ~clip & ~exclude
    leaf = cv2.morphologyEx(leaf.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    grow = int(max(3, ppc * 0.8))
    k, lab = cv2.connectedComponents(cv2.dilate(leaf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))))
    lab = lab * leaf
    sizes = np.bincount(lab.ravel(), minlength=k)
    edge = np.unique(np.r_[lab[:8].ravel(), lab[-8:].ravel(), lab[:, :8].ravel(), lab[:, -8:].ravel()])
    sizes[edge] = 0                                # 사진 가장자리에 걸린 덩어리(바닥, 옆 트레이)는 식물 후보에서 뺌
    sizes[0] = 0
    out = []
    for i in np.argsort(sizes)[::-1][:n]:
        ys, xs = np.nonzero(lab == i)
        c = np.array([xs.mean(), ys.mean()])
        out.append((c, 1.15 * np.percentile(np.hypot(xs - c[0], ys - c[1]), 99)))
    out.sort(key=lambda t: (round(t[0][1] / rgb.shape[0] * 3), t[0][0]))   # 위→아래 줄, 왼→오른쪽
    return np.array([c for c, _ in out]), np.array([r for _, r in out])


def tray_motion(ref_u8, u8, region):
    """기준 사진 → 이 사진의 이동·회전·배율 (2×3), 실패하면 None. 식물이 있는 트레이 영역의 특징점만 써서, 가만히 있는
    바닥·옆 트레이는 무시. 카메라가 고정이라 배율 0.9–1.1, 회전 15° 안이 아니면 잘못 맞춘 것으로 본다."""
    orb = cv2.ORB_create(5000)
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (ref_u8, u8))
    k1, d1 = orb.detectAndCompute(g1, region.astype(np.uint8))
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k2) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    m = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]   # 헷갈리는 짝은 버림
    if len(m) < 15:
        return None
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    cv2.setRNGSeed(0)
    T, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=5000,
                                         confidence=0.999)
    if T is None or inl.sum() < 15:
        return None
    scale = np.sqrt(abs(np.linalg.det(T[:, :2])))
    rot = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
    return T if 0.9 < scale < 1.1 and abs(rot) < 15 else None


def compose(T2, T1):
    """T1 다음 T2 (2×3 아핀 두 개를 합침)."""
    return np.hstack([T2[:, :2] @ T1[:, :2], (T2[:, :2] @ T1[:, 2] + T2[:, 2])[:, None]])


def chart_exclude(shape, quad):
    m = np.zeros(shape, np.uint8)
    c = quad.mean(0)
    cv2.fillPoly(m, [((quad - c) * 2.6 + c).astype(np.int32)], 1)
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--plants", type=int, default=6)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-recover", action="store_true", help="잎 위 포화 픽셀 복원을 끄고 비교 (예전 방식: 포화는 색에서 뺌)")
    ap.add_argument("--jpg-dir", type=Path, help="카메라 JPG가 RAW와 다른 폴더에 있을 때 (기본: RAW와 같은 폴더)")
    a = ap.parse_args()
    out = a.out or a.folder / "_light_check"
    out.mkdir(parents=True, exist_ok=True)

    s = Settings(prefer_raw=True)
    frames = analyze(a.folder, s, lambda p, m: print(f"[{p * 100:5.1f}%] {m}", flush=True))
    kind, _ = finalize(frames, s)
    frames = [f for f in frames if f.model is not None and f.det is not None and f.is_raw]
    print("모델:", kind, "· 사진", len(frames))

    data = {}
    for f in frames:
        ppc0, quad0 = frame_scale(f, frames)
        cor, clip, rec = corrected(f.path, f.model, SIDE, ppc0, quad0, recover=not a.no_recover)
        k = cor.shape[1] / f.props["img_w"]
        jdir = a.jpg_dir or f.path.parent
        jpg = next((p for p in (jdir / (f.path.stem + e) for e in (".JPG", ".jpg")) if p.exists()), None)
        cam = None if jpg is None else cv2.resize(load_rgb(jpg), cor.shape[1::-1], interpolation=cv2.INTER_AREA) / 255.0
        data[f.name] = (cor, clip, cam, f.det.quad * k, f.det.px_per_cm * k, rec)

    ref = min(frames, key=lambda f: data[f.name][1].mean())             # 포화가 가장 적은 사진
    cor, clip, _, q_ref, ppc_ref, _ = data[ref.name]
    centers, radii = plant_rois(cor, clip, ppc_ref, a.plants, chart_exclude(clip.shape, q_ref))
    print("기준 사진:", ref.name, "· 식물 중심", centers.round(0).tolist())
    vis = (np.clip(cor, 0, 1) * 255).astype(np.uint8).copy()          # 식물 위치 확인용
    for i, (c, r) in enumerate(zip(centers, radii), 1):
        cv2.circle(vis, tuple(int(v) for v in c), int(r), (255, 0, 255), 2)
        cv2.putText(vis, f"P{i}", tuple(int(v) for v in c), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(out / "light_check_plants.jpg"), vis[..., ::-1])

    rows = []
    yy, xx = np.mgrid[:cor.shape[0], :cor.shape[1]]
    lo, hi = (centers - radii[:, None]).min(0), (centers + radii[:, None]).max(0)
    region = (xx > lo[0]) & (xx < hi[0]) & (yy > lo[1]) & (yy < hi[1])        # 식물들을 감싼 사각형 ≈ 트레이
    ref_u8 = (np.clip(data[ref.name][0], 0, 1) * 255).astype(np.uint8)
    prev = None                                          # (앞 사진 그림, 기준→앞 사진 이동)
    for f in frames:
        cor, clip, cam, quad, ppc, rec = data[f.name]
        u8 = (np.clip(cor, 0, 1) * 255).astype(np.uint8)
        T, how = tray_motion(ref_u8, u8, region), "기준 사진과 맞춤"
        if T is None and prev is not None:               # 빛이 많이 달라 못 맞추면 앞 사진을 거쳐 맞춤
            reg = cv2.warpAffine(region.astype(np.uint8), prev[1], region.shape[::-1], flags=cv2.INTER_NEAREST)
            T2 = tray_motion(prev[0], u8, reg)
            T, how = (compose(T2, prev[1]), "앞 사진 거쳐 맞춤") if T2 is not None else (None, how)
        if T is None:
            T, how = (prev[1] if prev is not None else np.eye(2, 3)), "못 맞춤 → 앞 사진 위치 그대로"
        prev = (u8, T)
        print(f"  {f.name}: 트레이 이동 ({T[0, 2]:+.0f}, {T[1, 2]:+.0f}) px · {how}")
        cs = centers @ T[:, :2].T + T[:, 2]
        scale = np.sqrt(abs(np.linalg.det(T[:, :2])))
        for i, (c, r) in enumerate(zip(cs, radii * scale), 1):
            roi = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 < r ** 2
            base = {"file": f.name, "time": f.time, "plant": f"P{i}", "light_rel": f.props.get("light_rel", np.nan)}
            rows.append({**base, "method": "after", **measure(cor, roi, clip, ppc, True, rec)})
            if cam is not None:
                rows.append({**base, "method": "before", **measure(cam, roi, cam.min(-1) >= JPEG_WHITE, ppc, False)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "light_check.csv", index=False, encoding="utf-8-sig")

    df["day"] = pd.to_datetime(df["time"]).dt.date
    spread = (df.groupby(["method", "plant", "day"])[[m for m, _ in METRICS]].std()
              .groupby("method").mean().T)
    print("\n하루 안 흔들림 (식물·날짜별 표준편차의 평균)\n", spread.round(2).to_string())
    plot(df, spread, out / "light_check.png")
    print("그림:", out / "light_check.png")


def plot(df, spread, path):
    plt = _setup_mpl()
    times = sorted(df["time"].unique())
    x = {t: i for i, t in enumerate(times)}
    labels = [pd.Timestamp(t).strftime("%m/%d %H:%M") for t in times]
    days = [i for i in range(1, len(times)) if pd.Timestamp(times[i]).date() != pd.Timestamp(times[i - 1]).date()]
    fig, axes = plt.subplots(len(METRICS) + 1, 1, figsize=(8.2, 2.1 * (len(METRICS) + 1)), sharex=True)
    after_name = "RAW + 차트 보정 (색은 포화 안 된 픽셀만)"
    for ax, (m, title) in zip(axes, METRICS):
        for method, color, name in (("before", BEFORE, "카메라 JPG 그대로"), ("after", AFTER, after_name)):
            d = df[df["method"] == method]
            if d.empty:
                continue
            g = d.groupby("time")[m]
            xs = [x[t] for t in g.mean().index]
            ax.fill_between(xs, g.min().values, g.max().values, color=color, alpha=0.15, lw=0)
            ax.plot(xs, g.mean().values, color=color, lw=2, marker="o", ms=3.5,
                    label=f"{name} (하루 안 흔들림 {spread.loc[m, method]:.2f})")
        for i in days:
            ax.axvline(i - 0.5, color="#c3c2b7", lw=0.8)
        ax.set_title(title + " — 선: 식물 평균, 띠: 식물 사이 범위", loc="left", fontsize=9.5)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    ax = axes[-1]
    d = df[df["method"] == "after"].copy()
    d["recon_frac"] = d["recon_frac"].fillna(0) if "recon_frac" in d else 0.0
    g = d.groupby("time")[["glare_frac", "recon_frac"]].mean()
    xs = [x[t] for t in g.index]
    rec = g["recon_frac"].values
    ax.bar(xs, rec, color="#9fc2ea", width=0.6, label="되살림 (면적·그림에만 씀)")
    ax.bar(xs, g["glare_frac"].values - rec, bottom=rec, color="#8a8984", width=0.6, label="되살리지 못함")
    ax.set_title("잎 중 센서가 포화된 비율 (색 계산에서 뺌)", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    ax.set_ylim(0, 1)
    for i in days:
        ax.axvline(i - 0.5, color="#c3c2b7", lw=0.8)
    ax.set_xticks(range(len(times)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
