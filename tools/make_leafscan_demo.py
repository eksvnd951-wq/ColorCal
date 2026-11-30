"""잎 스캔 시험용 가상 사진 — 검은 매트 위에 떼어 놓은 잎 8장 + 미니 컬러체커 (실제 사진 아님).

  python tools/make_leafscan_demo.py  →  samples/leafscan_demo/leaves_demo.jpg (+ truth.json)
앱 '잎 스캔' 탭이나 python -m chartcal.leafscan samples/leafscan_demo 로 돌려 본다. 배포 zip에도 들어간다.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import make_demo  # noqa: E402
from chartcal.color import linear_to_srgb, srgb_to_linear  # noqa: E402

PPC = make_demo.PPC                      # 80 px/cm
W, H = make_demo.W, make_demo.H          # 3000 × 2250 px = 37.5 × 28.1 cm
OUT = ROOT / "samples" / "leafscan_demo"
MAT = (34, 34, 37)                       # 검은 매트
# (중심 x, y cm, 반지름 a, b cm, 각도, sRGB) — 두 줄, 서로 닿지 않게
LEAVES = [((5, 6), (2.6, 1.3), 10, (95, 165, 75)), ((12.5, 6.4), (2.2, 1.0), -25, (120, 170, 70)),
          ((20, 5.7), (1.8, 1.2), 60, (110, 165, 60)), ((27, 6.2), (2.0, 0.9), 15, (150, 160, 80)),
          ((5, 15.5), (3.0, 1.4), 0, (110, 170, 90)), ((12.5, 16.3), (1.5, 0.8), 30, (80, 140, 60)),
          ((20, 15.8), (2.4, 1.6), -45, (120, 160, 70)), ((27, 16), (1.2, 0.7), 80, (100, 155, 85))]
GAIN = np.array([1.08, 1.0, 0.85])       # 조명 색 (차트 보정으로 지워짐)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    img = np.zeros((H, W, 3), np.float32)
    img[:] = MAT
    truth = []
    for i, ((cx, cy), (a, b), ang, col) in enumerate(LEAVES, 1):
        cv2.ellipse(img, (int(cx * PPC), int(cy * PPC)), (int(a * PPC), int(b * PPC)), ang, 0, 360, col, -1,
                    cv2.LINE_AA)
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (int(cx * PPC), int(cy * PPC)), (int(a * PPC), int(b * PPC)), ang, 0, 360, 1, -1)
        truth.append({"leaf": i, "cx_cm": cx, "cy_cm": cy, "area_cm2": round(m.sum() / PPC ** 2, 2)})
    img = make_demo.paste(img, make_demo.pad_cutout().astype(np.float32), 32 * PPC, 24 * PPC, 12)
    ramp = np.linspace(1.0, 0.85, W, dtype=np.float32)[None, :, None]       # 조명이 한쪽으로 조금 어두움
    out = linear_to_srgb(srgb_to_linear(img / 255.0) * GAIN * ramp) * 255 + rng.normal(0, 1.5, img.shape)
    ex = Image.Exif()
    ex.get_ifd(0x8769)[36867] = datetime(2026, 11, 30, 10, 0).strftime("%Y:%m:%d %H:%M:%S")
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(OUT / "leaves_demo.jpg", quality=92, exif=ex)
    (OUT / "truth.json").write_text(json.dumps({"px_per_cm": PPC, "leaves": truth}, indent=1), encoding="utf-8")
    print("saved", OUT / "leaves_demo.jpg")


if __name__ == "__main__":
    main()
