"""검증·시연용 가상 온실 타임랩스 생성.

실제 카드 사진(samples/card_photo.jpg)에서 패드만 잘라 흙 배경에 비스듬히 붙이고,
식물 3개를 그린 뒤 프레임마다 조명(색온도·밝기)을 바꾼다.
  P1: 계속 자람 / P2: 4일째부터 생장 정지 + 점점 어두워짐 / P3: 변화 없음
  frame 5: 잎이 차트를 가림(검출 실패 → 이웃 프레임 보정) / frame 7: 카메라가 살짝 밀림
  frame 8: 그림자가 차트에만 드리움(차트 조명 불일치 경고 대상)

  python tools/make_demo.py  →  samples/demo_timelapse/*.jpg (+ truth.json)
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chartcal.color import linear_to_srgb, srgb_to_linear  # noqa: E402
from chartcal.detect import detect  # noqa: E402

W, H = 3000, 2250
PPC = 80.0                       # 가상 px/cm (패드 4.0×4.5 cm → 320×360 px)
N = 10
OUT = ROOT / "samples" / "demo_timelapse"


def pad_cutout():
    src = np.asarray(Image.open(ROOT / "samples" / "card_photo.jpg").convert("RGB"))
    d = detect(src)
    q = d.pad_quad
    s = q[np.argsort(q.sum(1))]                       # 좌상, ..., 우하
    tl, br = s[0], s[3]
    tr, bl = sorted(s[1:3], key=lambda p: p[1])
    w, h = int(4.0 * PPC), int(4.5 * PPC)
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(src, M, (w, h))


def soil(rng):
    base = np.zeros((H, W, 3), np.float32)
    base[:] = (72, 58, 48)
    base += rng.normal(0, 9, (H, W, 1))
    base[int(H * 0.78):] = (150, 150, 145)            # 아래쪽은 밝은 벤치
    return np.clip(base, 0, 255)


def rosette(img, cx, cy, r, color, rng_seed):
    rng = np.random.default_rng(rng_seed)
    col = np.array(color, np.float32)
    for k in range(9):
        a = 2 * np.pi * k / 9 + 0.2
        ex, ey = cx + 0.55 * r * np.cos(a), cy + 0.55 * r * np.sin(a)
        shade = col * (0.9 + 0.2 * rng.random())
        cv2.ellipse(img, (int(ex), int(ey)), (int(r * 0.5), int(r * 0.22)), np.degrees(a), 0, 360,
                    tuple(float(v) for v in shade), -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(r * 0.18), tuple(float(v) * 0.85 for v in col), -1, cv2.LINE_AA)


def paste(canvas, patch, cx, cy, angle):
    h, w = patch.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (cx - w / 2, cy - h / 2)
    warped = cv2.warpAffine(patch, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones((h, w), np.float32), M, (W, H))[..., None]
    return canvas * (1 - mask) + warped * mask


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pad = pad_cutout().astype(np.float32)
    lights = [(1.00, 1.00, 1.00, 1.00), (1.18, 1.00, 0.72, 1.10), (0.86, 1.00, 1.22, 0.85), (1.05, 1.00, 0.90, 1.30),
              (0.95, 1.00, 1.08, 0.70), (1.10, 1.00, 0.80, 1.00), (0.90, 1.00, 1.15, 1.15), (1.00, 1.00, 1.00, 0.80),
              (1.22, 1.00, 0.68, 0.95), (0.88, 1.00, 1.18, 1.05)]
    truth = []
    t0 = datetime(2026, 11, 1, 12, 0, 0)
    for i in range(N):
        img = soil(np.random.default_rng(i))
        r1 = 150 * (1 + 0.12 * i)
        r2 = 150 * (1 + 0.12 * min(i, 4))
        dark = max(0, i - 3) / (N - 4)
        c2 = np.array([95, 165, 75]) * (1 - 0.4 * dark)
        rosette(img, 700, 800, r1, (95, 165, 75), 1)
        rosette(img, 1500, 800, r2, c2, 2)
        rosette(img, 2300, 800, 150, (95, 165, 75), 3)
        dx = 15 if i == 7 else 0
        img = paste(img, pad, 1500 + dx, 1500, 37)
        if i == 5:                                     # 잎이 차트를 가림
            cv2.ellipse(img, (1500, 1500), (210, 120), 30, 0, 360, (80, 150, 70), -1, cv2.LINE_AA)
        if i == 8:                                     # 사람·잎 그림자가 차트에만 드리움 (빛 55% 감소)
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, (1500, 1500), 300, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), 25)[..., None]
            img = linear_to_srgb(srgb_to_linear(img / 255.0) * (1 - 0.55 * m)) * 255
        g = np.array(lights[i][:3]) * lights[i][3]
        lin = srgb_to_linear(img / 255.0) * g
        out = linear_to_srgb(lin) * 255 + rng.normal(0, 1.5, img.shape)
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        ex = Image.Exif()
        ex.get_ifd(0x8769)[36867] = (t0 + timedelta(days=i)).strftime("%Y:%m:%d %H:%M:%S")
        name = f"demo_{i:02d}.jpg"
        im.save(OUT / name, quality=92, exif=ex)
        truth.append({"file": name, "light_gain": g.round(3).tolist(), "r1_px": r1, "r2_px": r2,
                      "p2_darkening": round(0.4 * dark, 3), "card_shift_px": dx, "occluded": i == 5,
                      "card_shadow": i == 8})
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print("saved", N, "frames to", OUT)


if __name__ == "__main__":
    main()
