"""RAW(.orf/.dng) → 선형 카메라 RGB. 현상(화이트밸런스·감마·톤 커브·밝기 자동 조정)을 하지 않는다.

센서 값을 그대로 쓰므로 빛의 세기에 정비례하고(선형), JPEG보다 하이라이트가 덜 날아간다.
2×2 베이어 칸(R, G 두 개, B)을 한 픽셀로 묶어(가로·세로 절반) 보간 없이 읽는다.
값은 0(검정 수준) – 1(센서 포화). 포화된 칸은 색을 알 수 없으므로 따로 표시한다.
"""
import struct
from datetime import datetime

import numpy as np

try:
    import rawpy
except ImportError:          # RAW는 rawpy가 있을 때만
    rawpy = None

RAW_EXT = {".orf", ".dng"}
SAT = 0.98                   # 센서 값이 포화 수준의 이 비율을 넘으면 '포화'


def read_linear(path):
    """→ (선형 카메라 RGB float32 (H/2, W/2, 3), 채널별 포화 마스크 bool (H/2, W/2, 3), 정보 dict).
    2×2 칸 안의 같은 색 화소가 하나라도 포화되면 그 채널은 포화. 가장자리는 카메라 JPEG과 같은 구역으로 자른다.
    정보: 촬영 시 화이트밸런스 배율, 카메라→sRGB 행렬."""
    with rawpy.imread(str(path)) as raw:
        s = raw.sizes
        y0, x0 = s.crop_top_margin, s.crop_left_margin
        h, w = (s.crop_height or s.height), (s.crop_width or s.width)
        if y0 % 2 or x0 % 2:                         # 베이어 순서가 바뀌지 않게 짝수로
            y0, x0 = y0 // 2 * 2, x0 // 2 * 2
        h, w = h // 2 * 2, w // 2 * 2
        data = raw.raw_image_visible[y0:y0 + h, x0:x0 + w].astype(np.float32)
        colors = raw.raw_colors_visible[y0:y0 + 2, x0:x0 + 2]
        black = np.asarray(raw.black_level_per_channel, np.float32)
        white = float(raw.white_level)
        info = {"wb": np.asarray(raw.camera_whitebalance[:3], np.float64),
                "rgb_cam": np.asarray(raw.color_matrix, np.float64)[:, :3]}
    sums, clip3 = np.zeros((h // 2, w // 2, 3), np.float32), np.zeros((h // 2, w // 2, 3), bool)
    count = np.zeros(3)
    for i in (0, 1):
        for j in (0, 1):
            c = int(colors[i, j])
            ch = 1 if c == 3 else c                      # 두 번째 초록(G2) → G
            site = data[i::2, j::2]
            clip3[..., ch] |= site >= black[c] + SAT * (white - black[c])
            sums[..., ch] += (site - black[c]) / (white - black[c])
            count[ch] += 1
    return sums / count, clip3, info


def display(lin, info, pct=99.0, target=0.85):
    """선형 카메라 RGB → 보기·차트 검출용 sRGB uint8 (카메라 화이트밸런스 + 카메라 행렬 + 감마).
    밝기는 포화되지 않은 픽셀의 pct 백분위수가 target이 되게 맞춘다 (노출이 달라도 비슷하게 보이도록)."""
    from .color import linear_to_srgb
    wb = info["wb"] / info["wb"][1]
    rgb = np.clip((lin * wb.astype(np.float32)) @ info["rgb_cam"].T.astype(np.float32), 0, None)
    y = rgb[::4, ::4].mean(-1)
    scale = target / max(float(np.percentile(y[y < 0.97], pct)) if (y < 0.97).any() else 1.0, 1e-6)
    out = linear_to_srgb(np.clip(rgb * scale, 0, 1))
    return (out * 255 + 0.5).astype(np.uint8)


def load_lin(path, max_side=None):
    """→ (선형 카메라 RGB, 채널별 포화 마스크 (H,W,3), 정보). max_side면 축소(포화 화소가 섞인 픽셀은 포화).
    정보["scale"] = 축소 배율 (원래 크기 = 차트 검출 좌표 기준)."""
    import cv2
    lin, clip3, info = read_linear(path)
    full_w = lin.shape[1]
    if max_side and max(lin.shape[:2]) > max_side:
        k = max_side / max(lin.shape[:2])
        size = (max(1, round(lin.shape[1] * k)), max(1, round(lin.shape[0] * k)))
        lin = cv2.resize(lin, size, interpolation=cv2.INTER_AREA)
        clip3 = cv2.resize(clip3.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
    info["scale"] = lin.shape[1] / full_w
    return lin, clip3, info


def load(path, max_side=None):
    """→ (보기용 sRGB uint8, 선형 RAW를 sRGB로 인코딩한 float32, 채널별 포화 마스크 (H,W,3)).
    인코딩은 0–1 선형 값을 그대로 감마만 씌운 것이라 srgb_to_linear로 정확히 되돌아온다(보정 모델이 그렇게 읽음)."""
    from .color import linear_to_srgb
    lin, clip3, info = load_lin(path, max_side)
    return display(lin, info), linear_to_srgb(lin).astype(np.float32), clip3


def read_exif(path):
    """ORF·DNG(TIFF 구조)에서 촬영 시각·노출·카메라 모델. PIL은 ORF를 열지 못해 직접 읽는다."""
    out = {}
    try:
        with open(path, "rb") as fp:
            end = {b"II": "<", b"MM": ">"}.get(fp.read(2))
            if end is None:
                return out
            fp.seek(4)

            def ifd(offset):
                fp.seek(offset)
                n = struct.unpack(end + "H", fp.read(2))[0]
                return {tag: (typ, cnt, val) for tag, typ, cnt, val in
                        (struct.unpack(end + "HHI4s", fp.read(12)) for _ in range(n))}

            def value(entry):
                typ, cnt, val = entry
                size = {2: 1, 3: 2, 4: 4, 5: 8}.get(typ, 1) * cnt
                if size > 4:
                    fp.seek(struct.unpack(end + "I", val)[0])
                    val = fp.read(size)
                if typ == 2:
                    return val[:cnt].split(b"\0")[0].decode("ascii", "ignore").strip()
                if typ == 3:
                    return struct.unpack(end + "H", val[:2])[0]
                if typ == 4:
                    return struct.unpack(end + "I", val[:4])[0]
                if typ == 5:
                    num, den = struct.unpack(end + "II", val[:8])
                    return num / den if den else np.nan
                return None

            ifd0 = ifd(struct.unpack(end + "I", fp.read(4))[0])
            if 0x0110 in ifd0:
                out["model"] = value(ifd0[0x0110])
            if 0x8769 in ifd0:
                exif = ifd(value(ifd0[0x8769]))
                if 0x9003 in exif:
                    out["time"] = datetime.strptime(value(exif[0x9003]), "%Y:%m:%d %H:%M:%S")
                for key, tag in (("exposure_s", 0x829A), ("fnumber", 0x829D), ("iso", 0x8827), ("focal_mm", 0x920A)):
                    if tag in exif:
                        out[key] = float(value(exif[tag]))
    except (OSError, ValueError, struct.error):
        pass
    return out
