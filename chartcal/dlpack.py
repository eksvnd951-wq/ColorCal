"""딥러닝용 묶음 — 구글 드라이브에 올려 Colab의 leafseg가 읽는 zip 하나.

zip 안:
  images/<이름>.jpg   보정 사진. 폴더 전체를 같은 배율로 줄여 약 40 px/cm(설정값)로 맞춘다.
                      카메라가 고정이면 사진 크기가 모두 같아 잎 추적이 픽셀 단위로 맞는다.
  frames.csv          file, time, px_per_cm(사진마다 실제 값), img_w, img_h, use, status, flags, src
                      use = 0: 차트를 못 찾아 보정값을 빌렸거나 차트 조명 경고가 붙은 사진 (학습·분석에서 빼기 권장)
  report.csv · settings.json · 잎높이.csv(사진 폴더에 있으면)   ColorCal 기록 그대로
잎 라벨(마스크)은 images/의 사진 위에 그려야 크기가 맞는다.
"""
import csv
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class Writer:
    def __init__(self, path, ppc_target, ppc_ref, quality=95):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path, "w", zipfile.ZIP_STORED)    # JPEG는 이미 압축돼 있어 저장만
        self.k = ppc_target / ppc_ref if ppc_target and np.isfinite(ppc_ref) and ppc_ref > 0 else 1.0
        self.quality, self.rows = quality, []

    def add(self, f, img_u8, ppc, use):
        """보정된 사진 한 장 (원래 해상도, uint8 RGB)."""
        h, w = img_u8.shape[:2]
        if abs(self.k - 1) > 1e-3:
            img_u8 = cv2.resize(img_u8, (round(w * self.k), round(h * self.k)),
                                interpolation=cv2.INTER_AREA if self.k < 1 else cv2.INTER_CUBIC)
        buf = io.BytesIO()
        Image.fromarray(img_u8).save(buf, "JPEG", quality=self.quality)
        name = f"{f.path.stem}.jpg"
        self.z.writestr(f"images/{name}", buf.getvalue())
        self.rows.append({"file": name, "time": f.time.isoformat(sep=" ") if f.time else "",
                          "px_per_cm": round(ppc * self.k, 4) if np.isfinite(ppc) else "",
                          "img_w": img_u8.shape[1], "img_h": img_u8.shape[0], "use": int(use),
                          "status": f.status, "flags": " | ".join(f.flags), "src": f.path.name})

    def close(self, extra=()):
        if self.rows:
            s = io.StringIO()
            w = csv.DictWriter(s, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)
            self.z.writestr("frames.csv", "﻿" + s.getvalue())     # 엑셀에서 한글이 깨지지 않게
        for p in extra:
            if p is not None and Path(p).is_file():
                self.z.write(p, Path(p).name)
        self.z.close()
        return self.path
