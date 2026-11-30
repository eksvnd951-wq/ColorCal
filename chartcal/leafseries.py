"""잎 시계열 — 처리 전 자기 모양 대비 말림지수와 말림 시작 시점 (규칙 기반, 베타).

  python -m chartcal.leafseries <라벨 PNG 폴더 | coco.json> [--report report.csv] [--photos 보정 사진 폴더]
         [--ppc 40] [--treat "2026-11-03 09:00"] [--baseline-days 2] [--out 출력 폴더] [--raw] [--overlay] [--open]

말림지수 curl = 1 − aspect_env ÷ 기준   (aspect = 면적 ÷ 중심선 길이² = 평균 폭 ÷ 길이,
  _env = 가장자리 잔물결을 지운 윤곽으로 잼 → 꼬불꼬불해지는 것만으로는 말림지수가 움직이지 않게)
  잎이 모양을 유지한 채 자라면 aspect가 그대로라 0 근처에 머물고, 옆으로 말려 폭만 줄면 커진다.
  벼 잎말림지수 LRI = (펼친 폭 − 말린 폭) ÷ 펼친 폭을 사진으로 흉내 낸 것으로, '펼친 폭' 자리에 처리 전 자기 모양을 쓴다.
꼬불꼬불 증가 crinkle_rise = crinkle − 기준 crinkle (C3 상추형 → CAM 꼬불꼬불, 0 = 처리 전과 같음)
  잎 가장자리 잔물결이 늘어난 만큼. 말림지수와 따로 시작 시점을 찾는다. texture_rel = 표면 주름 그늘 ÷ 기준(사진을 줄 때).
sol_drop = 1 − solidity ÷ 기준 (가장자리가 오목해진 정도), area_rel = 면적 ÷ 기준 면적 (생장).
기준값 = 처리 시각 이전(없으면 처음 baseline_days일) 정상 프레임의 잎별 중앙값.
정상 프레임 = 가림 의심(occluded)이 아니고, 면적이 앞뒤 ±3장 중앙값의 0.8배 이상 (급락은 가림·분할 실패로 본다).

말림 시작: 꺾인 직선 y = a + b·t + c·max(0, t − t0)를 t0 격자(처리 이후, 양쪽 최소 3점)로 맞춰 오차가 가장 작은 t0.
  직선 y = a + b·t 대비 개선을 F 검정(p)과 ΔBIC로 보고, p < 0.01 · c > 0 · 시작 후 상승폭 ≥ 0.05면 onset_ok.
  t0를 고른 뒤 하는 검정이라 p는 실제보다 작게 나온다(대략적인 기준). 기본은 하루 중앙값으로 맞춘다(낮밤 잎 움직임 상쇄).
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .leaf import draw_leaves, iter_coco, labels_from_png, leaf_color, measure_frame
from .pipeline import IMAGE_EXT, read_exif
from .report import _setup_mpl, open_writable

JUMP = 0.8              # 면적이 앞뒤 ±3장 중앙값의 80% 미만으로 급락하면 제외
P_MAX = 0.01            # 꺾인 직선이 직선보다 나은지 (F 검정)
RISE_MIN = 0.05         # 시작 후 말림지수 상승폭 최소
CRINKLE_RISE_MIN = 0.05 # 시작 후 꼬불꼬불 상승폭 최소 (√ 척도: 상추형 0.03 → 0.05면 약 0.05)
MIN_PTS = 3             # 꺾이는 점 양쪽에 필요한 점 수
OVERLAY_MAX = 1600      # 겹쳐 그린 확인 그림의 긴 변
SUFFIXES = ("_cal", "_mask", "_masks", "_labels", "_label", "_leaves")
METRIC_COLS = ["area", "length", "width_max", "width_mean", "aspect", "aspect_env", "solidity", "convexity", "waviness",
               "crinkle", "ruffle",
               "bend", "contact", "frag", "edge", "occluded", "L", "a", "b", "R", "G", "B", "dgci", "texture", "cx", "cy"]
# 그림에 그릴 열: (축 이름, 시작 판정 상승폭, 낱말, 시작 시점을 맞출 열)
# 꼬불꼬불 지수(둘레가 늘어난 비율)는 물결 진폭의 제곱에 비례해 처음엔 천천히 오르므로, 시작 시점은 진폭에 비례하는 √ 척도로 찾는다.
SERIES = {"curl": ("말림지수", RISE_MIN, "말림", "curl"),
          "crinkle_rise": ("꼬불꼬불 증가", CRINKLE_RISE_MIN, "꼬불꼬불", "crinkle_amp")}


# ---------- 읽기 ----------

def key(name):
    """사진·마스크·보고서 이름 맞추기: 확장자와 ColorCal 접미사(_cal)·마스크 접미사를 떼고 소문자로."""
    s = Path(str(name)).stem.lower()
    while True:
        for suf in SUFFIXES:
            if s.endswith(suf):
                s = s[: -len(suf)]
                break
        else:
            return s


def iter_masks(src):
    """라벨 PNG 폴더 또는 COCO JSON → (파일 이름, 라벨, {값: 잎 이름} 또는 None)을 한 장씩."""
    src = Path(src)
    if src.suffix.lower() == ".json":
        yield from iter_coco(src)
        return
    for p in sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".tif", ".tiff")):
        yield p.name, labels_from_png(p), None


def frame_info(report=None, photos=None):
    """이름 열쇠 → {time, ppc, img_w, photo}. 시간·px/cm는 ColorCal report.csv가 우선, 없으면 사진 EXIF."""
    info = {}
    if photos:
        for p in sorted(Path(photos).iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                with Image.open(p) as im:
                    w = im.size[0]
                info[key(p.name)] = {"photo": p, "img_w": w, "time": read_exif(p).get("time")}
    if report:
        df = pd.read_csv(report, encoding="utf-8-sig")
        for _, r in df.iterrows():
            d = info.setdefault(key(r["file"]), {})
            if pd.notna(r.get("time")) and str(r.get("time")).strip():
                d["time"] = pd.Timestamp(r["time"]).to_pydatetime()
            if pd.notna(r.get("px_per_cm")) and str(r.get("px_per_cm")).strip():
                d["ppc"] = float(r["px_per_cm"])
            if "img_w" in r and pd.notna(r["img_w"]) and "photo" not in d:
                d["img_w"] = int(r["img_w"])
    return info


def measure_series(src, report=None, photos=None, ppc=None, overlay_dir=None, log=print):
    """마스크 전부 → 사진 × 잎 지표 표 (time, file, leaf, 지표…)."""
    info = frame_info(report, photos)
    rows, skipped = [], []
    if overlay_dir:
        Path(overlay_dir).mkdir(parents=True, exist_ok=True)
    for name, lab, names in iter_masks(src):
        fi = info.get(key(name), {})
        p = fi.get("ppc") or ppc
        if fi.get("time") is None or not p:
            skipped.append(name)
            continue
        scale = lab.shape[1] / fi["img_w"] if fi.get("img_w") else 1.0   # 마스크가 사진보다 작게 저장됐으면 환산
        rgb = None
        if fi.get("photo"):
            with Image.open(fi["photo"]) as im:
                rgb = np.asarray(im.convert("RGB").resize(lab.shape[::-1], Image.BILINEAR))
        leaves = measure_frame(lab, p * scale, None if rgb is None else rgb / 255.0, names)
        for r in leaves:
            rows.append({"time": fi["time"], "file": name, "leaf": r["leaf"],
                         **{k: r[k] for k in METRIC_COLS if k in r}})
        if overlay_dir:
            k = min(1.0, OVERLAY_MAX / max(lab.shape))
            base = rgb if rgb is not None else np.full((*lab.shape, 3), 40, np.uint8)
            base = cv2.resize(base, (round(lab.shape[1] * k), round(lab.shape[0] * k)), interpolation=cv2.INTER_AREA)
            out = draw_leaves(base, leaves, k)
            ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            (Path(overlay_dir) / f"{Path(name).stem}_leaves.jpg").write_bytes(buf.tobytes())
        log(f"  {name}: 잎 {len(leaves)}장")
    if skipped:
        log(f"[알림] 시간 또는 px/cm를 찾지 못해 건너뜀 {len(skipped)}장: {', '.join(skipped[:5])}"
            f"{' …' if len(skipped) > 5 else ''}  → --report(ColorCal report.csv)나 --photos, --ppc를 주세요.")
    if not rows:
        raise SystemExit("잴 수 있는 잎이 없습니다. 마스크 폴더와 시간·px/cm 정보(--report/--photos/--ppc)를 확인하세요.")
    return pd.DataFrame(rows).sort_values(["leaf", "time"]).reset_index(drop=True)


# ---------- 기준값·말림지수 ----------

def add_curl(df, treat=None, baseline_days=2.0):
    """잎별 기준값(처리 전 정상 프레임 중앙값) 대비 curl·sol_drop·area_rel. day = 처리(없으면 첫 사진) 이후 일수."""
    df = df.sort_values(["leaf", "time"]).reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"])
    med = df.groupby("leaf")["area"].transform(lambda a: a.rolling(7, center=True, min_periods=1).median())
    df["jump"] = df["area"] < JUMP * med
    df["valid"] = ~df["occluded"].astype(bool) & ~df["jump"]
    origin = pd.Timestamp(treat) if treat is not None else df["time"].min()
    base_end = origin if treat is not None else origin + pd.Timedelta(days=baseline_days)
    cols = [c for c in ("aspect", "aspect_env", "solidity", "area", "crinkle", "ruffle", "texture") if c in df.columns]
    base = df[df["valid"] & (df["time"] < base_end)].groupby("leaf")[cols].median()
    df = df.join(base.add_suffix("_base"), on="leaf")
    asp = "aspect_env" if "aspect_env" in df.columns else "aspect"      # 잔물결을 지운 폭/길이 → 꼬불꼬불과 분리
    df["curl"] = 1 - df[asp] / df[f"{asp}_base"]
    df["sol_drop"] = 1 - df["solidity"] / df["solidity_base"]
    df["area_rel"] = df["area"] / df["area_base"]
    if "crinkle" in df.columns:
        df["crinkle_rise"] = df["crinkle"] - df["crinkle_base"]
        df["crinkle_amp"] = np.sqrt(df["crinkle"].clip(lower=0)) - np.sqrt(df["crinkle_base"].clip(lower=0))
    if "ruffle" in df.columns:
        df["ruffle_rise"] = df["ruffle"] - df["ruffle_base"]
    if "texture" in df.columns:
        df["texture_rel"] = df["texture"] / df["texture_base"]
    df["day"] = (df["time"] - origin) / pd.Timedelta(days=1)
    return df, origin, (base_end - origin) / pd.Timedelta(days=1)


def hinge_fit(t, y, t_min=-np.inf, step=0.05):
    """꺾인 직선 y = a + b·t + c·max(0, t − t0). t0는 t_min 이후, 양쪽에 MIN_PTS점 이상 남는 범위를 step일 간격으로 탐색."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(t)
    if n < 2 * MIN_PTS + 1:
        return None
    ts = np.sort(t)
    lo, hi = max(t_min, ts[MIN_PTS - 1]), ts[-MIN_PTS]
    if hi <= lo:
        return None
    X0 = np.c_[np.ones(n), t]
    sse0 = float(((y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]) ** 2).sum())
    best = None
    for t0 in np.arange(lo, hi + step / 2, step):
        X = np.c_[X0, np.maximum(0, t - t0)]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        sse = float(((y - X @ beta) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, t0, beta)
    sse1, t0, (a, b, c) = best
    d2 = n - 4
    f = (sse0 - sse1) / 2 / (sse1 / d2) if sse1 > 1e-15 else np.inf
    p = (d2 / (d2 + 2 * f)) ** (d2 / 2) if np.isfinite(f) else 0.0      # F(2, d2) 꼬리 확률 (닫힌 식)
    eps = 1e-12
    dbic = n * np.log((sse1 + eps) / n) + 4 * np.log(n) - n * np.log((sse0 + eps) / n) - 2 * np.log(n)
    return {"t0": float(t0), "a": float(a), "b": float(b), "c": float(c), "p": float(p), "dbic": float(dbic),
            "n": n, "t_end": float(ts[-1])}


def daily(g):
    """하루(달력 날짜) 중앙값 — 낮밤 잎 움직임으로 생기는 흔들림을 줄인다."""
    cols = [c for c in ("curl", "area_rel", "sol_drop", "crinkle_rise", "crinkle_amp", "ruffle_rise", "texture_rel")
            if c in g.columns]
    return g.groupby(g["time"].dt.floor("D")).agg(day=("day", "mean"), **{c: (c, "median") for c in cols})


def rising_part(t, y, win=3):
    """말림이 다 진행돼 평평해진 뒤의 점을 뺀다 — 이동 중앙값이 최댓값의 90%에 처음 닿는 곳까지.
    꺾인 직선 하나로 오르막과 그 뒤 평지를 함께 맞추면 시작 시점이 앞당겨지기 때문."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    order = np.argsort(t)
    t, y = t[order], y[order]
    ys = pd.Series(y).rolling(win, center=True, min_periods=1).median().to_numpy()
    top = np.nanmax(ys) if len(ys) else np.nan
    if not np.isfinite(top) or top <= 0:
        return t, y
    i = int(np.argmax(ys >= 0.9 * top))
    return t[: i + 1], y[: i + 1]


def onset(v, col, t_min, raw, rise_min):
    """잎 하나의 col 시계열에서 시작 시점 → (판정, 맞춤 결과 또는 None)."""
    v = v[v[col].notna()]
    if not len(v):
        return False, None
    d = v[["day", col]] if raw else daily(v)
    fit = hinge_fit(*rising_part(d["day"], d[col], 7 if raw else 3), t_min)
    if not fit:
        return False, None
    fit["rise"] = (fit["b"] + fit["c"]) * (fit["t_end"] - fit["t0"])
    return fit["p"] < P_MAX and fit["c"] > 0 and fit["rise"] >= rise_min, fit


def summarize(df, t_min=0.0, raw=False):
    """잎별 요약: 기준값, 말림·꼬불꼬불 시작(처리 후 일수), 기울기, 마지막 날 값, 판정."""
    out = []
    origin = df["time"].iloc[0] - pd.Timedelta(days=float(df["day"].iloc[0]))
    for leaf, g in df.groupby("leaf", sort=False):
        v = g[g["valid"]]
        last = v[v["time"].dt.floor("D") == v["time"].max().floor("D")] if len(v) else v
        row = {"leaf": leaf, "n_frames": len(g), "n_excluded": int((~g["valid"]).sum()),
               "aspect_base": g["aspect_base"].iloc[0], "solidity_base": g["solidity_base"].iloc[0],
               "area_base": g["area_base"].iloc[0],
               "curl_final": last["curl"].median(), "area_rel_final": last["area_rel"].median(),
               "sol_drop_final": last["sol_drop"].median()}
        for col, (_, rise_min, _, fit_col) in SERIES.items():
            if fit_col not in g.columns:
                continue
            pre = "" if col == "curl" else "crinkle_"
            ok, fit = onset(v, fit_col, t_min, raw, rise_min)
            if fit:
                row.update({f"{pre}slope_per_day": fit["b"] + fit["c"], f"{pre}rise": fit["rise"],
                            f"{pre}p": fit["p"], f"{pre}dbic": fit["dbic"]})
            row[f"{pre}onset_ok"] = ok
            row[f"{pre}onset_day"] = fit["t0"] if ok else np.nan
            row[f"{pre}onset_time"] = origin + pd.Timedelta(days=fit["t0"]) if ok else pd.NaT
        if "crinkle_rise" in g.columns:
            row["crinkle_base"] = g["crinkle_base"].iloc[0]
            row["crinkle_final"] = last["crinkle_rise"].median()
        if "ruffle_rise" in g.columns:
            row["ruffle_final"] = last["ruffle_rise"].median()
        row["note"] = ("기준값 없음(처리 전 정상 사진 없음)" if pd.isna(row["aspect_base"]) else
                       "말림 시작" if row["onset_ok"] else "말림 없음·불확실")
        out.append(row)
    cols = ["leaf", "onset_ok", "onset_day", "onset_time", "slope_per_day", "rise", "curl_final",
            "crinkle_onset_ok", "crinkle_onset_day", "crinkle_onset_time", "crinkle_slope_per_day", "crinkle_final",
            "ruffle_final",
            "area_rel_final", "sol_drop_final", "p", "dbic", "crinkle_p", "aspect_base", "solidity_base", "crinkle_base",
            "area_base", "n_frames", "n_excluded", "note"]
    s = pd.DataFrame(out)
    return s.reindex(columns=[c for c in cols if c in s.columns]).sort_values("leaf", key=lambda c: c.map(_natural))


def _natural(name):
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return (int(digits) if digits else 0, str(name))


# ---------- 그림 ----------

def _hex(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


def curl_ylim(df, col="curl"):
    c = df[col].dropna()
    if c.empty:
        return -0.1, 0.3
    return min(-0.05, float(np.percentile(c, 1)) - 0.02), max(0.15, float(np.percentile(c, 99)) + 0.03)


def curl_panel(ax, g, s, truth_day=None, ylim=None, raw=False, col="curl"):
    """잎 하나의 말림지수(또는 꼬불꼬불 증가): 사진별(회색 점), 하루 중앙값(색 선), 제외(빨간 ×),
    추정 시작(색 점선), 실제 시작(검은 점선)."""
    leaf, pre, word = s["leaf"], "" if col == "curl" else "crinkle_", SERIES[col][2]
    color = _hex(leaf_color(leaf))
    lo, hi = ylim or curl_ylim(g, col)
    ok, bad = g[g["valid"]], g[~g["valid"]]
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.axvline(0, color="#9e9e9e", lw=1.0)
    ax.plot(ok["day"], ok[col], ".", ms=3, color="#b0b0b0", label="사진별")
    if len(ok):
        d = ok[["day", col]] if raw else daily(ok)
        ax.plot(d["day"], d[col], "-o", ms=3, lw=1.5, color=color, label="하루 중앙값")
    if len(bad):
        ax.plot(bad["day"], bad[col].clip(lo, hi), "x", ms=4, color="#d62728", label="제외(가림 등)")
    title = f"{leaf}  {word} 없음"
    if s.get(f"{pre}onset_ok"):
        ax.axvline(s[f"{pre}onset_day"], color=color, ls="--", lw=1.4, label="추정 시작")
        title = f"{leaf}  {word} 시작 {s[f'{pre}onset_day']:.1f}일째"
    if truth_day is not None:
        ax.axvline(truth_day, color="black", ls=":", lw=1.4, label="실제 시작")
        title += f" (실제 {truth_day:g}일)"
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_ylim(lo, hi)


TITLES = {"curl": "잎 말림지수 = 1 - (폭/길이) ÷ 처리 전 (폭/길이)   ·   0 = 처리 전 모양, 클수록 옆으로 말림",
          "crinkle_rise": "꼬불꼬불 증가 = 가장자리 꼬불꼬불 지수 - 처리 전   ·   0 = 처리 전(C3 상추형), 클수록 꼬불꼬불(CAM 쪽)"}


def plot_curl(df, summary, path, truth=None, raw=False, col="curl"):
    """잎별 말림지수(col="crinkle_rise"면 꼬불꼬불 증가) 곡선 + 추정 시작일 [+ 실제 시작일, truth = {잎: 처리 후 일수}]."""
    plt = _setup_mpl()
    leaves = list(summary["leaf"])
    ncol = min(3, len(leaves))
    nrow = int(np.ceil(len(leaves) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 2.5 * nrow), sharex=True, sharey=True, squeeze=False)
    ylim = curl_ylim(df, col)
    for ax, leaf in zip(axes.flat, leaves):
        curl_panel(ax, df[df["leaf"] == leaf], summary[summary["leaf"] == leaf].iloc[0],
                   (truth or {}).get(leaf), ylim, raw, col)
    for ax in axes.flat[len(leaves):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("처리 후 일수")
    for ax in axes[:, 0]:
        ax.set_ylabel(SERIES[col][0])
    handles = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.suptitle(TITLES[col], y=1.06, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------- 저장·실행 ----------

def save_csv(df, path):
    df = df.copy()
    num = df.select_dtypes("float").columns
    df[num] = df[num].round(5)
    with open_writable(path) as fh:
        df.to_csv(fh, index=False)


def run(src, report=None, photos=None, ppc=None, treat=None, baseline_days=2.0, out=None, raw=False,
        overlay=False, truth=None, log=print, crinkle_truth=None):
    src = Path(src)
    out = Path(out) if out else src.with_name(f"{src.stem if src.suffix else src.name}_leaf")
    out.mkdir(parents=True, exist_ok=True)
    log(f"잎 지표 계산: {src}")
    df = measure_series(src, report, photos, ppc, out / "overlays" if overlay else None, log)
    df, origin, base_end = add_curl(df, treat, baseline_days)
    summary = summarize(df, base_end, raw)                       # 시작 시점은 기준 기간이 끝난 뒤에서만 찾음
    cols = ["time", "day", "file", "leaf"] + [c for c in METRIC_COLS if c in df.columns] + \
           [c for c in ("jump", "valid", "curl", "crinkle_rise", "ruffle_rise", "texture_rel", "sol_drop", "area_rel")
            if c in df.columns]
    save_csv(df[cols], out / "leaf_metrics.csv")
    save_csv(summary, out / "leaf_summary.csv")
    plot_curl(df, summary, out / "leaf_curl.png", truth, raw)
    if "crinkle_rise" in df.columns:
        plot_curl(df, summary, out / "leaf_crinkle.png", crinkle_truth, raw, "crinkle_rise")
    log(f"\n잎 {len(summary)}장 · 사진 {df['file'].nunique()}장 · 기준 = "
        f"{'처리 시각 ' + str(origin) + ' 이전' if treat else f'처음 {baseline_days:g}일'}")
    for _, s in summary.iterrows():
        msg = f"말림 {s['onset_day']:.1f}일째 시작" if s["onset_ok"] else s["note"]
        if s.get("crinkle_onset_ok"):
            msg += f" · 꼬불꼬불 {s['crinkle_onset_day']:.1f}일째 시작"
        log(f"  {s['leaf']:>6}: {msg} · 마지막 날 말림지수 {s['curl_final']:+.3f}"
            f"{' · 꼬불꼬불 증가 %+.3f' % s['crinkle_final'] if 'crinkle_final' in s else ''}"
            f" · 면적 {s['area_rel_final']:.2f}배")
    log(f"\n저장: {out}")
    return df, summary, out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chartcal.leafseries",
                                 description="잎 마스크 시계열 → 잎별 형태 지표·말림지수·말림 시작 시점 (규칙 기반, 베타)")
    ap.add_argument("masks", help="잎 라벨 PNG 폴더(사진과 같은 이름, 잎마다 고유 값) 또는 COCO JSON")
    ap.add_argument("--report", help="ColorCal report.csv (시간·px/cm)")
    ap.add_argument("--photos", help="보정된 사진 폴더 (색 지표·겹쳐 그리기, report가 없으면 EXIF 시간)")
    ap.add_argument("--ppc", type=float, help="px/cm (report가 없을 때. --photos를 주면 사진 기준, 아니면 마스크 기준)")
    ap.add_argument("--treat", help='처리 시작 시각, 예: "2026-11-03 09:00" (없으면 처음 --baseline-days일을 기준)')
    ap.add_argument("--baseline-days", type=float, default=2.0)
    ap.add_argument("--out", help="출력 폴더 (기본: <마스크>_leaf)")
    ap.add_argument("--raw", action="store_true", help="시작 시점을 하루 중앙값 대신 사진 하나하나로 추정")
    ap.add_argument("--overlay", action="store_true", help="overlays/에 윤곽·중심선 확인 그림 저장")
    ap.add_argument("--open", action="store_true", help="끝나면 그래프 열기")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _, _, out = run(a.masks, a.report, a.photos, a.ppc, a.treat, a.baseline_days, a.out, a.raw, a.overlay)
    if a.open and hasattr(os, "startfile"):
        os.startfile(out / "leaf_curl.png")


if __name__ == "__main__":
    main()
