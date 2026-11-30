"""결과 표(CSV)와 공유용 HTML 보고서."""
import base64
import csv
import io
from datetime import datetime
from pathlib import Path

import numpy as np

from . import reference as ref
from .color import srgb_to_lab_d50, srgb_to_linear, linear_srgb_to_lab_d50
from .correct import MODELS
from .terms import REFS, glossary, plain_unit, title

BEFORE, AFTER = "#eb6834", "#2a78d6"     # 보정 전 = 주황, 보정 후 = 파랑 (앱 전체에서 동일)


def _mean(a):
    if a is None:
        return ""
    a = np.asarray(a, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else float("nan")


GLARE_NOTE = 0.3      # plants.csv: 개체의 이 비율 넘게 포화(반사)면 L*·DGCI를 덜 믿으라고 적음


def plant_key(pid):
    """식물 번호 정렬: P2 < P10, 첫 사진에 없던 것(별표)은 뒤로."""
    s = str(pid)
    d = "".join(ch for ch in s if ch.isdigit())
    return s.endswith("*"), int(d) if d else 0, s


def plant_ids(frames):
    return sorted({p["id"] for f in frames for p in f.plants}, key=plant_key)


def _plant_cols(frames):
    cols = ["area_cm2", "hue", "glare_frac", "recon_frac", "L", "a", "b", "C", "h", "R", "G", "B", "dgci", "solidity",
            "fractal_dim", "n_tips", "tip_reach", "tip_width"]
    if any("height_cm" in p for f in frames for p in f.plants):
        cols.append("height_cm")                        # 면적 보정에 쓴 잎 높이
    return cols


def plant_rows(frames):
    """식물 표(plants.csv): 사진 × 식물마다 한 줄 — report.csv의 식물 열(P1_L …)을 세로로 풀고 쓸지 말지를 붙인 것.
    use = 1이면 색 분석에 써도 되는 사진(자기 차트로 보정, 차트 조명 경고 없음). note에 빼는 이유·주의할 점."""
    from .pipeline import LIGHT_FLAG
    cols = _plant_cols(frames)
    rows = []
    for f in frames:
        why = [x for x in f.flags if x.startswith(LIGHT_FLAG)]
        if f.status == "neighbor":
            why.append(f"차트를 못 찾아 {f.model_from}의 보정을 빌림")
        for p in sorted(f.plants, key=lambda p: plant_key(p["id"])):
            note = list(why)
            g = p.get("glare_frac")
            if g is not None and np.isfinite(g) and g >= GLARE_NOTE:
                note.append(f"잎의 {g:.0%}가 반사로 포화 — L*·DGCI는 그늘진 쪽으로 치우침 (hue는 괜찮음)")
            r = {"file": f.name, "time": f.time.isoformat(sep=" ") if f.time else "", "plant": p["id"],
                 "use": 0 if why else 1, "note": " | ".join(note)}
            for m in cols:
                v = p.get(m)
                r[m] = "" if v is None or not np.isfinite(v) else round(v, 4)
            rows.append(r)
    return rows


# 식물별 변화 그림·하루 표 (plants_trends.png, plants_daily.csv): 열, 제목, 반사(포화)에 치우치는지
TRENDS = [(k, title(k), glare) for k, glare in (
    ("area_cm2", False), ("L", True), ("a", True), ("b", True), ("C", True), ("h", True), ("dgci", True),
    ("solidity", False), ("fractal_dim", False), ("tip_width", False), ("tip_reach", False), ("n_tips", False))]
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]   # Okabe–Ito


def _glossary_html(keys):
    """논문식 3선 표: 형질 · 기호 · 단위 · 정의 · 출처, 아래에 출처 전체 서지."""
    cell = "padding:5px 14px 5px 0;text-align:left;vertical-align:top"
    head = "".join(f"<th style='{cell};border-bottom:1px solid #222'>{h}</th>" for h in ("형질", "영문", "기호", "단위", "정의", "출처"))
    terms = glossary(keys, extra=())
    rows = "".join(
        f"<tr><td style='{cell};white-space:nowrap'>{t.name}</td><td style='{cell};white-space:nowrap'>{t.english}</td>"
        f"<td style='{cell}'>{t.symbol or '–'}</td>"
        f"<td style='{cell}'>{plain_unit(t.unit) or '–'}</td><td style='{cell}'>{t.definition}</td>"
        f"<td style='{cell};white-space:nowrap'><i>{t.ref or '–'}</i></td></tr>" for t in terms)
    refs = sorted({t.ref for t in terms if t.ref})
    notes = "".join(f"<div>{REFS[r]}</div>" for r in refs if r in REFS)
    return ("<table style='font-size:12px;color:#222;margin:6px 0 4px;border-collapse:collapse;"
            "border-top:2px solid #222;border-bottom:2px solid #222'>"
            "<caption style='text-align:left;padding-bottom:4px'><b>용어 설명</b></caption>"
            f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
            f"<div style='font-size:11px;color:#555;margin-bottom:10px'>{notes}</div>")


def daily_rows(frames):
    """하루 × 식물 중앙값 (plants_daily.csv): plants.csv에서 use = 1인 사진만. L*·a*·b*·DGCI처럼 반사(포화)에 치우치는 값은
    그 식물의 포화 비율이 GLARE_NOTE 밑인 사진만 쓴다 (색상각·면적·모양은 반사에 거의 안 흔들림)."""
    rows = [r for r in plant_rows(frames) if r["use"] == 1 and r["time"]]
    groups = {}
    for r in rows:
        groups.setdefault((r["time"][:10], r["plant"]), []).append(r)
    out = []
    for (day, pid), rs in sorted(groups.items(), key=lambda t: (t[0][0], plant_key(t[0][1]))):
        d = {"date": day, "plant": pid, "n_photos": len(rs)}
        clear = [r for r in rs if r.get("glare_frac") != "" and r["glare_frac"] < GLARE_NOTE]
        d["n_low_glare"] = len(clear)
        for key, _, glare in TRENDS:
            vals = [r[key] for r in (clear if glare else rs) if r.get(key, "") != ""]
            d[key] = round(float(np.median(vals)), 4) if vals else ""
        out.append(d)
    return out


def _trend_png(plt, frames):
    """식물마다 하루 중앙값을 지표별 작은 그래프로 → PNG 바이트 (없으면 None)."""
    import matplotlib.dates as mdates
    days = daily_rows(frames)
    if not days:
        return None
    pids = sorted({d["plant"] for d in days}, key=plant_key)
    keys = [t for t in TRENDS if any(d[t[0]] != "" for d in days)]
    dates = sorted({d["date"] for d in days})
    span = (datetime.fromisoformat(dates[-1]) - datetime.fromisoformat(dates[0])).days + 1
    every = max(1, -(-span // 8))                               # 눈금은 하루 단위 (날짜가 겹치지 않게), 8개 안팎
    ncol = 2
    nrow = (len(keys) + 1) // 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.3 * nrow), sharex=True, squeeze=False)
    for ax, (key, title, glare) in zip(axes.ravel(), keys):
        for i, pid in enumerate(pids):
            pts = [(datetime.fromisoformat(d["date"]), d[key]) for d in days if d["plant"] == pid and d[key] != ""]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, marker="o", ms=3, lw=1.6, color=PALETTE[i % len(PALETTE)], label=pid)
        ax.set_title(title + (" · 반사 적은 사진만" if glare else ""), loc="left", fontsize=9)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=every))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(pids), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def frame_rows(frames):
    rows = []
    plant_ids_ = plant_ids(frames)
    plant_cols = _plant_cols(frames)
    for f in frames:
        pr = f.props
        r = {
            "file": f.name,
            "time": f.time.isoformat(sep=" ") if f.time else "",
            "status": f.status,
            "model_from": f.model_from,
            "dE00_before": _mean(f.de_before),
            "dE00_after": _mean(f.de_after),
            "dE00_after_LOOCV": _mean(f.de_loo),
            "dE00_after_max": "" if f.de_after is None else round(float(np.nanmax(f.de_after)), 3),
        }
        for k in ("fit_de", "px_per_cm", "scale_src", "card_x", "card_y", "gain_R", "gain_G", "gain_B",
                  "exposure_gain", "chart_light", "wb_RG", "wb_BG", "cct_before", "cct_after", "L_before", "L_after",
                  "n_clipped", "chart_shade", "look", "img_w", "img_h"):
            v = pr.get(k, "")
            r[k] = round(v, 4) if isinstance(v, float) else v
        for k in ("exposure_s", "fnumber", "iso"):
            r[k] = f.exif.get(k, "")
        for pid in plant_ids_:
            p = next((p for p in f.plants if p["id"] == pid), None)
            for m in plant_cols:
                v = None if p is None else p.get(m)
                r[f"{pid}_{m}"] = "" if v is None or not np.isfinite(v) else round(v, 4)
        r["flags"] = " | ".join(f.flags)
        rows.append(r)
    return rows


def open_writable(path):
    """엑셀 등에서 파일을 열어 둬서 덮어쓸 수 없으면 '이름_시각' 새 파일로 저장한다."""
    path = Path(path)
    try:
        return open(path, "w", newline="", encoding="utf-8-sig")
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        print(f"[알림] {path.name}이(가) 다른 프로그램에서 열려 있어 {alt.name}으로 저장합니다.")
        return open(alt, "w", newline="", encoding="utf-8-sig")


def latest(out, stem, suffix):
    """가장 최근에 저장된 report*.csv 같은 파일 (open_writable이 새 이름으로 저장했을 때 대비)."""
    files = sorted(Path(out).glob(f"{stem}*{suffix}"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def write_csvs(frames, out):
    out = Path(out)
    rows = frame_rows(frames)
    with open_writable(out / "report.csv") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    prows = plant_rows(frames)
    if prows:                             # 식물 지표를 켰을 때: 사진 × 식물마다 한 줄 (읽기·피벗용)
        with open_writable(out / "plants.csv") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prows[0].keys()))
            w.writeheader()
            w.writerows(prows)
    drows = daily_rows(frames) if prows else []
    if drows:                             # 하루 × 식물 중앙값 (분석용 사진만)
        with open_writable(out / "plants_daily.csv") as fh:
            w = csv.DictWriter(fh, fieldnames=list(drows[0].keys()))
            w.writeheader()
            w.writerows(drows)
    with open_writable(out / "patches.csv") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "patch", "label", "clip_frac", "R_before", "G_before", "B_before",
                    "ref_L", "ref_a", "ref_b", "L_before", "a_before", "b_before",
                    "L_after", "a_after", "b_after", "dE00_before", "dE00_after", "dE00_LOOCV"])
        def num(a, i):                  # 자기 보정이 없는 사진(이웃 보정)·포화 칸은 빈칸
            return "" if a is None or not np.isfinite(a[i]) else round(float(a[i]), 3)

        for f in frames:
            if f.det is None or f.model is None:
                continue
            lab_b = srgb_to_lab_d50(f.det.rgb)
            lab_a = linear_srgb_to_lab_d50(f.model.apply_lin(srgb_to_linear(f.det.rgb)))
            for i, n in enumerate(ref.NAMES):
                w.writerow([f.name, n, ref.LABELS[i], round(float(f.det.clip[i]), 3),
                            *np.round(f.det.rgb[i] * 255, 1), *ref.REF_LAB[i], *np.round(lab_b[i], 2),
                            *np.round(lab_a[i], 2), round(float(f.de_before[i]), 3), num(f.de_after, i), num(f.de_loo, i)])
    return rows


# ---------- HTML ----------

def _fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e4df", "grid.linewidth": 0.6, "font.size": 9})
    return plt


def _series(frames, key):
    x = [f.time or i for i, f in enumerate(frames)]
    return x, [f.props.get(key, np.nan) if key in f.props else np.nan for f in frames]


def _line_chart(plt, frames, specs, title, ylabel):
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for key, label, color in specs:
        x, y = (_series(frames, key) if isinstance(key, str) else key)
        ax.plot(x, y, marker="o", ms=3, lw=1.6, color=color, label=label)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel(ylabel)
    if len(specs) > 1:
        ax.legend(frameon=False, fontsize=8, ncol=len(specs), loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.autofmt_xdate()
    return _fig_png(fig)


def _light_chart(plt, frames, tol):
    """차트 조명 일관성: 회색 띠 밖(빨간 ▼)은 그늘·반사 의심."""
    from .pipeline import light_flagged
    det = [f for f in frames if "chart_light" in f.props]
    if not det:
        return None
    x = [f.time or i for i, f in enumerate(det)]
    y = [f.props["chart_light"] for f in det]
    bad = [light_flagged(f) for f in det]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.axhspan(1 / (1 + tol), 1 + tol, color="#c3c2b7", alpha=0.3, lw=0)
    ax.plot(x, y, color="#8a8984", lw=1.2)
    ax.scatter([a for a, b in zip(x, bad) if not b], [v for v, b in zip(y, bad) if not b], s=18, color=AFTER,
               label="정상", zorder=3)
    if any(bad):
        ax.scatter([a for a, b in zip(x, bad) if b], [v for v, b in zip(y, bad) if b], s=46, color="#d03b3b",
                   marker="v", label="그늘·반사 의심", zorder=4)
    ax.set_title(f"차트 조명 일관성 (1 = 앞뒤 사진과 같은 빛, 회색 띠 ±{tol * 100:.0f}% 밖 = 의심)", loc="left", fontsize=10)
    ax.set_ylabel("상대 비율")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.autofmt_xdate()
    return _fig_png(fig)


def write_html(frames, kind, out, light_tol=0.25, plant_map=None):
    """plant_map: 식물 번호 그림(JPEG 바이트, render.plant_map_sheet) — 있으면 보고서에 넣는다."""
    from .pipeline import light_flagged
    plt = _setup_mpl()
    all_frames = frames
    light_png = _light_chart(plt, all_frames, light_tol)
    # 그래프에서는 보정값을 빌린 사진과 차트 조명이 이상한 사진을 뺀다
    n_dark = sum(f.status == "dark" for f in all_frames)
    frames = [f for f in frames if f.status not in ("neighbor", "dark") and not light_flagged(f)]
    good = [f for f in frames if f.de_after is not None]
    x = [f.time or i for i, f in enumerate(frames)]
    de_b = [np.nanmean(f.de_before) if f.de_before is not None else np.nan for f in frames]
    de_l = [np.nanmean(f.de_loo) if f.de_loo is not None else np.nan for f in frames]
    charts = [light_png] if light_png else []
    charts += [
        _line_chart(plt, frames, [((x, de_b), "보정 전", BEFORE), ((x, de_l), "보정 후 (LOOCV)", AFTER)],
                    "차트 색 오차 (낮을수록 기준색에 가까움)", "평균 ΔE00"),
        _line_chart(plt, frames, [("L_before", "보정 전", BEFORE), ("L_after", "보정 후", AFTER)],
                    "이미지 평균 밝기", "L*"),
        _line_chart(plt, frames, [("cct_before", "보정 전", BEFORE), ("cct_after", "보정 후", AFTER)],
                    "회색 칸 기준 겉보기 색온도", "K"),
        _line_chart(plt, frames, [("exposure_gain", "노출 이득", AFTER)], "보정이 적용한 밝기 배율 (1 = 그대로)", "배"),
        _line_chart(plt, frames, [("px_per_cm", "px/cm", AFTER)], "크기 기준 (값이 바뀌면 카메라·카드가 움직인 것)", "px/cm"),
    ]
    pids = plant_ids(frames)
    if pids:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        for pid in pids:
            ax.plot(x, [next((p["area_cm2"] for p in f.plants if p["id"] == pid), np.nan) for f in frames],
                    marker="o", ms=3, lw=1.4, label=pid)
        corrected = any("height_cm" in p for f in frames for p in f.plants)
        ax.set_title("식물체 투영면적 (PSA, 베타)" + (" · 잎 높이 보정 적용" if corrected else ""), loc="left", fontsize=10)
        ax.set_ylabel("cm²")
        ax.legend(frameon=False, fontsize=8, ncol=min(6, len(pids)))
        fig.autofmt_xdate()
        charts.append(_fig_png(fig))
    trend_html = ""
    trend_png = _trend_png(plt, all_frames)
    if trend_png:
        (Path(out) / "plants_trends.png").write_bytes(trend_png)
        trend_html = ("<h2>식물별 변화</h2><p style='font-size:13px;color:#555'>식물마다 하루 중앙값입니다 "
                      "(차트 조명 경고·이웃 보정 사진은 뺌). L*·a*·b*·C*·h°·DGCI는 그 식물이 반사로 많이 포화된 사진(30% 넘음)도 뺐습니다. "
                      "모든 식물이 같은 날 함께 오르내리는 것은 날씨(광) 영향이니, 처리구와 대조구를 같은 날끼리 비교하세요. "
                      "값은 plants_daily.csv(하루)와 plants.csv(사진마다)에 있습니다.</p>"
                      + _glossary_html([k for k, _, _ in TRENDS]) +
                      f"<img src='data:image/png;base64,{base64.b64encode(trend_png).decode()}'>")
    map_html = ""
    if plant_map:
        potted = any(f.pots for f in all_frames)
        how = ("화분(흰 원) 안의 식물만 넣고, 번호는 화분 순서(위→아래 줄, 왼→오른쪽)입니다. 화분 밖 모종·매트·화분 속 이끼는 "
               "표에서 뺐습니다. 화분 밖으로 뻗은 잎은 그 식물로 셉니다." if potted else
               "화분을 찾지 못해 보이는 식물을 모두 넣었습니다. 번호는 첫 사진에서 위→아래 줄, 왼→오른쪽 순서이고, "
               "별표(*)는 첫 사진에 없던 덩어리입니다.")
        map_html = ("<h2>식물 번호</h2><p style='font-size:13px;color:#555'>표의 P1, P2 …가 사진의 어느 식물인지 보여 줍니다 "
                    f"(첫 사진과 마지막 사진). {how} 그 뒤로는 그 식물이 있던 자리를 따라갑니다. "
                    "식물마다 한 줄인 표는 plants.csv입니다.</p>"
                    f"<img src='data:image/jpeg;base64,{base64.b64encode(plant_map).decode()}'>")

    def thumbs(f):
        b = base64.b64encode(f.thumb_before).decode() if f.thumb_before else ""
        a = base64.b64encode(f.thumb_after).decode() if f.thumb_after else ""
        return (f"<figure><img src='data:image/jpeg;base64,{b}'><img src='data:image/jpeg;base64,{a}'>"
                f"<figcaption>{f.name} — 왼쪽 보정 전 / 오른쪽 보정 후</figcaption></figure>")

    picks = [good[0], good[len(good) // 2], good[-1]] if len(good) >= 3 else good
    rows = [r for r in frame_rows(all_frames) if r["status"] != "dark"]     # 밤 사진은 report.csv에만
    cols = ["file", "time", "status", "dE00_before", "dE00_after_LOOCV", "exposure_gain", "chart_light",
            "cct_before", "cct_after", "px_per_cm", "flags"]
    table = "".join("<tr>" + "".join(f"<td>{r.get(c, '')}</td>" for c in cols) + "</tr>" for r in rows)
    n_ok = sum(f.det is not None for f in all_frames)
    n_nb = sum(f.status == "neighbor" for f in all_frames)
    n_lt = sum(light_flagged(f) for f in all_frames)
    excl = []
    if n_nb:
        excl.append(f"차트를 못 찾아 다른 사진의 보정값을 빌린 {n_nb}장")
    if n_lt:
        excl.append(f"차트가 그늘·반사를 받은 것으로 보이는 {n_lt}장")
    dark_note = (f"<p style='font-size:13px;color:#555'>밤 사진 {n_dark}장은 너무 어두워 건너뛰었습니다 "
                 "(이 보고서의 그래프·표에는 없고 report.csv에 status = dark로 남습니다).</p>") if n_dark else ""
    mb = np.nanmean([np.nanmean(f.de_before) for f in good]) if good else np.nan
    ma = np.nanmean([np.nanmean(f.de_loo) for f in good]) if good else np.nan
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>ColorCal 보고서</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-size:22px}} .kpi{{display:flex;gap:12px;flex-wrap:wrap}} .kpi div{{background:#f4f4f1;border-radius:8px;padding:10px 14px}}
.kpi b{{display:block;font-size:20px}} img{{max-width:100%}} figure img{{width:49%}} table{{border-collapse:collapse;font-size:12px;width:100%}}
td,th{{border-bottom:1px solid #e5e4df;padding:4px 6px;text-align:left}} figcaption{{font-size:12px;color:#555}}</style>
<h1>ColorCal 보정 보고서</h1>
<p>생성: {datetime.now():%Y-%m-%d %H:%M} · 모델: <b>{MODELS.get(kind, kind)}</b> · 차트: CHARTTU 미니 24색 (패드 {ref.PAD_LONG_CM}×{ref.PAD_SHORT_CM} cm)</p>
<div class="kpi"><div>이미지<b>{len(all_frames) - n_dark}</b></div><div>차트 검출<b>{n_ok}</b></div>
<div>평균 ΔE00 보정 전<b>{mb:.2f}</b></div><div>평균 ΔE00 보정 후 (LOOCV)<b>{ma:.2f}</b></div></div>
<p style="font-size:13px;color:#555">ΔE00: 사람 눈 기준 색 차이. 1 이하는 거의 구분 불가, 2–3은 자세히 보면 보이는 정도, 5 이상은 뚜렷한 차이.
LOOCV는 한 칸씩 빼고 보정식을 만든 뒤 그 칸을 맞혀 본 값이라 실제 성능에 가깝다.</p>
{dark_note}
<h2>시간에 따른 변화</h2>
{f"<p style='font-size:13px;color:#555'>{' · '.join(excl)}은 첫 그래프(차트 조명) 외의 그래프에서 뺐습니다 (아래 표에는 포함).</p>" if excl else ""}
{''.join(f"<img src='data:image/png;base64,{c}'>" for c in charts)}
{map_html}
{trend_html}
<h2>보정 전후 예시</h2>{''.join(thumbs(f) for f in picks)}
<h2>프레임별 결과</h2><div style="overflow-x:auto"><table><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr>{table}</table></div>
</html>"""
    (Path(out) / "report.html").write_text(html, encoding="utf-8")
