"""검출 오버레이, 색칸 비교표, 정면 보정 차트 이미지."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import reference as ref
from .color import linear_to_srgb
from .detect import CELL, INSET, Detection, to_uint8, warp_chart

_SRC = np.float32([[0, 0], [ref.COLS * CELL, 0], [ref.COLS * CELL, ref.ROWS * CELL], [0, ref.ROWS * CELL]])


def _font(size):
    for name in ("malgun.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _to_img(pts, quad):
    H = cv2.getPerspectiveTransform(_SRC, np.float32(quad))
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def draw_overlay(img_u8, det: Detection, max_side=1600, crop=False):
    """원본 위에 차트 테두리·샘플링 영역·A1 표시. crop=True면 차트 주변만 잘라 크게."""
    img = to_uint8(img_u8).copy()
    lw = max(2, int(max(img.shape[:2]) / 600))
    q = det.quad.astype(np.int32)
    if det.pad_quad is not None:
        cv2.polylines(img, [det.pad_quad.astype(np.int32)], True, (255, 210, 0), lw)
    cv2.polylines(img, [q], True, (0, 255, 255), lw)
    a, b = CELL * INSET, CELL * (1 - INSET)
    for r in range(ref.ROWS):
        for c in range(ref.COLS):
            box = [[c * CELL + a, r * CELL + a], [c * CELL + b, r * CELL + a],
                   [c * CELL + b, r * CELL + b], [c * CELL + a, r * CELL + b]]
            color = (255, 60, 60) if det.clip[r * ref.COLS + c] >= 0.2 else (255, 255, 255)
            cv2.polylines(img, [_to_img(box, det.quad).astype(np.int32)], True, color, max(1, lw // 2))
    a1 = _to_img([[CELL * 0.5, CELL * 0.5]], det.quad)[0]
    cv2.circle(img, tuple(int(v) for v in a1), lw * 3, (255, 0, 255), -1)
    if crop:
        pts = det.pad_quad if det.pad_quad is not None else det.quad
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        m = 0.25 * max(x1 - x0, y1 - y0)
        h, w = img.shape[:2]
        img = img[int(max(0, y0 - m)):int(min(h, y1 + m)), int(max(0, x0 - m)):int(min(w, x1 + m))]
    im = Image.fromarray(img)
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def rectified(img_u8, det, model=None, cell=50, corrected=None):
    """정면으로 편 차트 (보정 전, 보정 후). corrected: 이미 보정한 사진(RAW는 보기용 사진에 모델을 바로 못 씌움)."""
    before = warp_chart(to_uint8(img_u8), det.quad, cell)
    if corrected is not None:
        return before, warp_chart(to_uint8(corrected), det.quad, cell)
    after = None if model is None else to_uint8(model.apply_srgb(before / 255.0))
    return before, after


def swatches(rgb_before, rgb_after, de_after, cell=96):
    """칸마다 세 줄: [보정 전 | 보정 후 | 기준]. 아래에 칸 이름과 보정 후 ΔE00."""
    reference = linear_to_srgb(ref.REF_LIN)
    pad, text_h = 4, 22
    W, H = ref.COLS * (cell + pad) + pad, ref.ROWS * (cell + text_h + pad) + pad
    im = Image.new("RGB", (W, H), (250, 250, 248))
    d = ImageDraw.Draw(im)
    f = _font(14)
    for i, name in enumerate(ref.NAMES):
        r, c = divmod(i, ref.COLS)
        x, y = pad + c * (cell + pad), pad + r * (cell + text_h + pad)
        third = cell // 3
        for k, col in enumerate((rgb_before[i], None if rgb_after is None else rgb_after[i], reference[i])):
            if col is None:
                continue
            fill = tuple(int(v * 255 + 0.5) for v in np.clip(col, 0, 1))
            d.rectangle([x + k * third, y, x + (k + 1) * third - 1, y + cell], fill=fill)
        label = name if de_after is None or np.isnan(de_after[i]) else f"{name}  ΔE {de_after[i]:.1f}"
        d.text((x + 2, y + cell + 3), label, fill=(40, 40, 40), font=f)
    return im


# ---------- 식물 번호 그림 ----------

def plant_map(rgb_u8, labels, plants, title="", width=1000, pots=None):
    """보정 사진 위에 식물마다 윤곽과 번호·면적을 그린다 (표의 P1, P2 …가 어느 식물인지).
    labels: 식물 라벨(크기는 달라도 됨; plants[i]["label"] 값), 넓이 1 cm² 미만은 윤곽만.
    pots: 화분 원 [(x, y, r) 사진 비율] (track.pot_names) — 있으면 흰 원으로 그리고 모든 식물을 노란 굵은 표지로.
    없으면: 식물 색(색상각이 넓이 가중 중앙값에서 15° 안)이고 넓이가 가장 큰 것의 1/3 이상이면 노란 굵은 표지, 나머지는 작은 회색 표지."""
    img = Image.fromarray(to_uint8(rgb_u8))
    img = img.resize((width, max(1, round(img.height * width / img.width))), Image.LANCZOS)
    lab = cv2.resize(np.asarray(labels, np.float32), img.size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    d = ImageDraw.Draw(img)
    for x, y, r in pots or []:
        x, y, r = x * img.width, y * img.height, r * img.width
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=max(1, round(2 * width / 1000)))
    hues = np.array([p.get("hue", np.nan) for p in plants], float)
    areas = np.array([p["area_cm2"] for p in plants], float)
    ok = np.isfinite(hues)
    ref_hue = np.nan
    if ok.any():
        o = np.argsort(hues[ok])
        cum = np.cumsum(areas[ok][o])
        ref_hue = hues[ok][o][np.searchsorted(cum, cum[-1] / 2)]
    main = [bool(pots) or bool(np.isfinite(h) and abs(h - ref_hue) <= 15 and a >= np.nanmax(areas) / 3)
            for h, a in zip(hues, areas)]
    s = width / 1000
    big, small, head = _font(round(26 * s)), _font(round(16 * s)), _font(round(22 * s))
    for p, m in sorted(zip(plants, main), key=lambda t: t[1]):
        cnts, _ = cv2.findContours((lab == p["label"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            pts = [(float(a), float(b)) for a, b in c[:, 0]]
            if len(pts) > 2:
                d.line(pts + [pts[0]], fill=(255, 214, 0) if m else (120, 220, 255), width=max(1, round((3 if m else 2) * s)))
    for p, m in sorted(zip(plants, main), key=lambda t: t[1]):
        if not m and p["area_cm2"] < 1.0:
            continue
        t = f"{p['id']}  {p['area_cm2']:.0f} cm²" if m else f"{p['id']} {p['area_cm2']:.0f}"
        f, pad = (big, round(6 * s)) if m else (small, round(3 * s))
        bb = d.textbbox((0, 0), t, font=f)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        cx = min(max(p["cx"] * img.width, w / 2 + pad + 2), img.width - w / 2 - pad - 2)
        cy = min(max(p["cy"] * img.height, h / 2 + pad + 2), img.height - h / 2 - pad - 4)
        d.rounded_rectangle([cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad + 2], round(5 * s),
                            fill=(255, 214, 0) if m else (40, 40, 40))
        d.text((cx - w / 2, cy - h / 2 - bb[1]), t, font=f, fill=(0, 0, 0) if m else (230, 230, 230))
    if not title:
        return img
    bar = round(40 * s)
    out = Image.new("RGB", (img.width, img.height + bar), (255, 255, 255))
    ImageDraw.Draw(out).text((round(8 * s), round(6 * s)), title, font=head, fill=(0, 0, 0))
    out.paste(img, (0, bar))
    return out


def plant_map_sheet(panels, gap=12):
    """식물 번호 그림 여러 장을 옆으로 붙인다 → PIL 이미지."""
    h = max(p.height for p in panels)
    out = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), h), (255, 255, 255))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + gap
    return out
