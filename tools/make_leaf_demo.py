"""가상 잎 말림 타임랩스 — chartcal.leafseries 검증·시연용.

위에서 본 로제트 하나에 도란형 잎 6장(약한 물결 가장자리)을 그린다.
  L1–L3 (염 처리 모의): 처리 후 생장이 느려지다 8·9·11일째(처리 후 5·6·8일)부터 옆으로 말리고 생장이 멈춘다.
        말림 = 투영 반폭 w·(1 − r(t)·sin(πu)^0.5), r은 6일에 걸쳐 0 → 0.35
  L4–L6 (대조 모의): 하루 4% 등방 생장, 말림 없음. L5·L6은 서로 맞닿아 있다(contact 확인용).
21일 × 하루 3장(08·12·16시), 40 px/cm, 처리 3일째 09:00.
잡음: 프레임마다 화분 회전 ±5°·이동 ±2 mm, 잎마다 경계 1 px 팽창·침식(각 15%), 한낮 잎 들림(길이 방향 투영 최대 −1.5%).

  python tools/make_leaf_demo.py  →  samples/leaf_demo/ (masks/ 16비트 라벨, photos/ 렌더 사진, report.csv, truth.json)
                                     + 분석 결과 samples/leaf_demo/results/ + 그림 samples/leaf_curl_demo.png
"""
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PPC = 40.0
SIZE = 1000                                  # 25 × 25 cm
START = datetime(2026, 11, 2)
TREAT = datetime(2026, 11, 5, 9, 0)
DAYS, HOURS = 21, (8, 12, 16)
BASE_CM = 0.9                                # 로제트 중심 → 잎 밑동
ROLL_MAX, ROLL_DAYS = 0.35, 6.0
# 이름, 방위각(°), 처음 길이(cm), 최대 폭 ÷ 길이, 중심선 휨(1/cm), 말림 시작(처리 후 일수, None = 대조)
LEAVES = [("L1", 20, 3.2, 0.50, 0.03, 5.0), ("L2", 80, 3.0, 0.55, -0.04, 6.0), ("L3", 140, 3.4, 0.48, 0.02, 8.0),
          ("L4", 200, 3.1, 0.52, -0.03, None), ("L5", 252, 3.3, 0.50, 0.03, None), ("L6", 288, 3.0, 0.54, -0.02, None)]


def times(days=DAYS):
    return [START + timedelta(days=d, hours=h) for d in range(days) for h in HOURS]


def growth(td, td0, onset):
    """크기 배율. 대조: 하루 4%. 염: 처리 전 4%, 처리 후 2%, 말림 시작부터 정지. td = 처리 후 일수, td0 = 첫 사진."""
    if onset is None:
        return 1.04 ** (td - td0)
    return 1.04 ** (min(td, 0) - td0) * 1.02 ** float(np.clip(td, 0, onset))


def roll(td, onset):
    return 0.0 if onset is None else ROLL_MAX * float(np.clip((td - onset) / ROLL_DAYS, 0, 1))


def outline(L, W, kappa, eps, k, phase, r, lift, n=240):
    """잎 윤곽(cm, 밑동 = 원점, 잎끝 = +x)과 중심선."""
    u = np.linspace(0, 1, n)
    s = u * L * lift                                          # 잎이 들리면 길이 방향 투영이 짧아짐
    h = W / 2 * np.sin(np.pi * u ** 1.4) ** 0.9 * (1 + eps * np.sin(2 * np.pi * k * u + phase))
    h = h * (1 - r * np.sin(np.pi * u) ** 0.5)                # 옆으로 말림: 가운데 폭이 가장 많이 줄어듦
    mid = np.c_[s, kappa * s ** 2 / 2]
    nrm = np.c_[-kappa * s, np.ones_like(s)] / np.hypot(1, kappa * s)[:, None]
    return np.vstack([mid + nrm * h[:, None], (mid - nrm * h[:, None])[::-1]]), mid


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def frame(t, rng, shapes):
    """사진 한 장 → (라벨 uint16, 잎별 중심선 px, 잎별 말림 r)."""
    td = (t - TREAT).total_seconds() / 86400
    td0 = (times()[0] - TREAT).total_seconds() / 86400
    lift = 1 - 0.015 * np.sin(np.pi * np.clip((t.hour - 6) / 12, 0, 1))
    spin, shift = rng.uniform(-5, 5), rng.uniform(-0.2, 0.2, 2)
    lab = np.zeros((SIZE, SIZE), np.uint16)
    mids, rolls = {}, {}
    for i, ((name, az, L0, ar, kappa, onset), (eps, k, phase)) in enumerate(zip(LEAVES, shapes), 1):
        g, r = growth(td, td0, onset), roll(td, onset)
        poly, mid = outline(L0 * g, ar * L0 * g, kappa / g, eps, k, phase, r, lift)
        R = _rot(az + spin)
        base = _rot(spin) @ (BASE_CM * g * np.array([np.cos(np.radians(az)), np.sin(np.radians(az))]))
        to_px = lambda p: ((p @ R.T + base + shift) * PPC + SIZE / 2)
        m = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillPoly(m, [np.round(to_px(poly) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        noise = rng.choice([-1, 0, 1], p=[0.15, 0.7, 0.15])  # 분할 경계 잡음 ±1 px
        if noise:
            m = (cv2.dilate if noise > 0 else cv2.erode)(m, np.ones((3, 3), np.uint8))
        lab[m > 0] = i
        mids[name], rolls[name] = to_px(mid), r
    return lab, mids, rolls, td


def render(lab, mids, rolls, td, rng):
    """흙 배경 + 잎(가운데가 밝은 음영, 잎맥). 염 처리 잎은 처리 후 점점 어두워지고 말리면 붉은 기."""
    low = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 25)
    soil = np.array([0.36, 0.28, 0.21], np.float32) * (1 + 0.6 * low / (low.std() + 1e-6) * 0.12)[..., None]
    img = soil * (1 + rng.normal(0, 0.05, (SIZE, SIZE, 1)).astype(np.float32))
    for i, (name, *_, onset) in enumerate(LEAVES, 1):
        m = (lab == i).astype(np.uint8)
        if not m.any():
            continue
        col = np.array([0.25, 0.50, 0.20], np.float32) * (1 + 0.04 * (i - 3.5) / 3.5)
        if onset is not None:
            col = col * (1 - 0.3 * np.clip(td / 12, 0, 1)) + np.array([0.08, -0.02, 0.0]) * rolls[name] / ROLL_MAX
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        shade = 0.72 + 0.28 * np.sqrt(dt / max(dt.max(), 1))
        img[m > 0] = (col[None, :] * shade[m > 0][:, None])
        rib = np.zeros_like(m)
        cv2.polylines(rib, [np.round(mids[name]).astype(np.int32).reshape(-1, 1, 2)], False, 1, 2, cv2.LINE_AA)
        img[(rib > 0) & (m > 0)] *= 1.18
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 0.008, img.shape).astype(np.float32)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def make(out, photos=True, seed=0, days=DAYS):
    """out/ 아래에 masks/, (photos/), report.csv, truth.json을 만든다. days: 촬영 일수(짧게 해서 빠른 시험용)."""
    out = Path(out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    if photos:
        (out / "photos").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    shapes = [(0.025, 4, rng.uniform(0, 2 * np.pi)) for _ in LEAVES]   # 가장자리 물결 (잎마다 고정)
    rows = []
    for n, t in enumerate(times(days), 1):
        stem = f"IMG_{n:04d}"
        lab, mids, rolls, td = frame(t, rng, shapes)
        ok, buf = cv2.imencode(".png", lab)
        (out / "masks" / f"{stem}_cal.png").write_bytes(buf.tobytes())
        if photos:
            exif = Image.Exif()
            exif[306] = t.strftime("%Y:%m:%d %H:%M:%S")
            Image.fromarray(render(lab, mids, rolls, td, rng)).save(out / "photos" / f"{stem}_cal.jpg", quality=85, exif=exif)
        rows.append({"file": f"{stem}.JPG", "time": t.isoformat(sep=" "), "status": "ok",
                     "px_per_cm": round(PPC * (1 + rng.normal(0, 0.002)), 4), "img_w": SIZE, "img_h": SIZE})
    with open(out / "report.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    truth = {"ppc": PPC, "treat": TREAT.isoformat(sep=" "), "roll_max": ROLL_MAX, "roll_days": ROLL_DAYS,
             "leaves": {name: {"group": "염 처리" if onset is not None else "대조", "onset_day": onset}
                        for name, *_, onset in LEAVES}}
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def demo_figure(df, summary, truth, demo, path):
    """위: 윤곽·중심선 확인 그림 3장, 아래: 잎별 말림지수 (실제 vs 추정 시작일)."""
    from chartcal.leaf import labels_from_png, leaf_color, measure_frame
    from chartcal.leafseries import curl_panel, curl_ylim
    from chartcal.report import _setup_mpl
    plt = _setup_mpl()
    fig = plt.figure(figsize=(10.8, 9.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1], hspace=0.42, wspace=0.14)
    files = sorted((demo / "masks").glob("*.png"))
    for j, idx in enumerate((1, 31, 61)):
        f = files[idx]
        with Image.open(demo / "photos" / f"{f.stem}.jpg") as im:
            rgb = np.asarray(im.convert("RGB"))
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(rgb[100:900, 100:900], extent=(100, 900, 900, 100))
        for r in measure_frame(labels_from_png(f), PPC):
            col = "#%02x%02x%02x" % leaf_color(r["leaf"])
            c = np.vstack([r["_cnt"], r["_cnt"][:1]])
            ax.plot(c[:, 0], c[:, 1], color=col, lw=1.6)
            ax.plot(r["_mid"][:, 0], r["_mid"][:, 1], color="white", lw=1.1)
            tip = max(r["_mid"][[0, -1]], key=lambda q: np.hypot(*(q - SIZE / 2)))
            pos = tip + 34 * (tip - SIZE / 2) / max(np.hypot(*(tip - SIZE / 2)), 1)
            ax.text(*pos, r["leaf"], color=col, fontsize=9, fontweight="bold", ha="center", va="center")
        day = df.loc[df["file"] == f.name, "day"].iloc[0]
        ax.set_title(f"처리 {'전 ' if day < 0 else '후 '}{abs(day):.1f}일", fontsize=10)
        ax.set_xlim(100, 900)
        ax.set_ylim(900, 100)
        ax.axis("off")
    ylim = curl_ylim(df)
    for k, leaf in enumerate(summary["leaf"]):
        ax = fig.add_subplot(gs[1 + k // 3, k % 3])
        curl_panel(ax, df[df["leaf"] == leaf], summary[summary["leaf"] == leaf].iloc[0],
                   truth["leaves"][leaf]["onset_day"], ylim)
        if k // 3 == 1:
            ax.set_xlabel("처리 후 일수")
        if k % 3 == 0:
            ax.set_ylabel("말림지수")
    handles = {}
    for ax in fig.axes:
        for h, lab_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab_, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.suptitle("가상 잎 말림 타임랩스: L1–L3은 처리 후 5·6·8일째부터 말림, L4–L6은 자라기만 함 (흰 선 = 중심선)",
                 fontsize=10.5, y=0.985)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    from chartcal.leafseries import run
    demo = make(ROOT / "samples" / "leaf_demo")
    truth = json.loads((demo / "truth.json").read_text(encoding="utf-8"))
    onsets = {k: v["onset_day"] for k, v in truth["leaves"].items()}
    df, summary, out = run(demo / "masks", report=demo / "report.csv", photos=demo / "photos",
                           treat=truth["treat"], out=demo / "results", truth=onsets)
    demo_figure(df, summary, truth, demo, ROOT / "samples" / "leaf_curl_demo.png")
    print("\n실제 vs 추정 시작일 (처리 후 일수)")
    for _, s in summary.iterrows():
        true = onsets[s["leaf"]]
        est = f"{s['onset_day']:.2f}" if s["onset_ok"] else "없음"
        print(f"  {s['leaf']}: 실제 {'없음' if true is None else true:>4}  추정 {est}")


if __name__ == "__main__":
    main()
