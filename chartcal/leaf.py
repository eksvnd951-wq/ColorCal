"""개별 잎 형태 지표 (규칙 기반, 베타) — 잎 말림 정량.

입력은 잎 마스크다. 라벨 이미지(잎마다 고유 값, 0 = 배경), 겹칠 수 있는 마스크 목록(모델 출력 그대로), COCO JSON 모두 된다.
어떤 분할 모델(SAM2, YOLO, 자체 모델)의 결과든 같은 잣대로 재므로, 모델끼리 비교하는 '하류 평가기'로도 쓴다.
같은 잎은 날짜가 바뀌어도 같은 이름이어야 시계열(leafseries.py: 말림지수·시작일)을 낼 수 있다.

잎 하나의 지표 (길이 cm, 면적 cm²)
  area        투영 면적 (구멍을 채운 가장 큰 조각)
  length      중심선 길이 — 굽은 잎도 따라 잰다
  width_max   가장 넓은 곳의 폭 (중심선 위 최대 내접원 지름)
  width_mean  평균 폭 = 면적 ÷ 길이
  aspect      면적 ÷ 길이² (= 평균 폭 ÷ 길이). 잎이 옆으로 말리면 작아진다
  aspect_env  잔물결을 지운 윤곽으로 잰 aspect → 말림지수의 기반 (가장자리가 꼬불꼬불해져도 흔들리지 않게)
  solidity    면적 ÷ 볼록껍질 면적. 가장자리가 오목해지면 작아진다
  convexity   볼록껍질 둘레 ÷ 윤곽 둘레. 가장자리가 구불구불할수록 작아진다
  waviness    윤곽이 꺾인 각도 합 ÷ 360° − 1. 볼록한 윤곽은 0, 물결·오목할수록 커진다 (큰 굴곡 위주)
  crinkle     잔물결(꼬불꼬불) 지수 = 잔물결까지 따라 잰 둘레 ÷ 잔물결(파장 < 약 0.75 cm)을 지운 둘레 − 1
  ruffle      큰 물결(상추형) 지수 = 큰 물결까지 따라 잰 둘레 ÷ 물결을 모두 지운 둘레 − 1
              아이스플랜트 잎은 단계마다 다르다: V1 어린 잎은 매끈(둘 다 0 근처), V4–5 C3 잎은 큰 물결(ruffle↑),
              성숙·CAM 쪽 작은 잎은 잔물결로 꼬불꼬불(crinkle↑). 둘 다 해상도·회전과 무관, 매끈한 타원 ≈ 0.01
  bend        1 − 양 끝 직선거리 ÷ 길이. 잎이 활처럼 휘면 커진다
  contact     다른 잎과 맞닿은 윤곽 비율        frag      가장 큰 조각을 뺀 나머지 조각 비율
  edge        사진 가장자리에 걸림              occluded  contact > 0.25, frag > 0.1, edge 중 하나 → 지표를 믿기 어려움
  (사진을 주면) L, a, b, R, G, B, dgci — 보정된 색 평균
              texture — 표면 주름 그늘: 잎 안쪽 1–5 mm 크기 밝기 무늬 세기 ÷ 평균 밝기. 주름·꼬임이 지면 커진다
              (블래더 세포 반짝임과 잎 전체 밝기 기울기는 뺀다. 조명 영향을 받으니 같은 시간대 사진끼리 비교)
"""
import heapq
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from .color import srgb_to_lab_d50

CONTACT_FLAG = 0.25     # 윤곽의 25% 넘게 다른 잎과 맞닿으면 가림 의심
FRAG_FLAG = 0.10        # 떨어져 나간 조각이 10% 넘으면 가림 의심
SKEL_MAX = 300          # 골격을 구할 때 잎 영역의 긴 변 상한 (px) — 큰 사진에서도 빠르게
SMOOTH_PERIM = 0.006    # 둘레·볼록도·solidity용 윤곽 평활 폭 (둘레 대비) — 픽셀 계단만 지움
SMOOTH_TURN = 0.02      # 물결 지수용 평활 폭 (둘레 대비) — 볼록 도형이 해상도·회전과 무관하게 0 근처
ENV_FRAC = 0.08         # 물결을 모두 지운 잎 모양: 마스크를 √면적 × 0.08만큼 흐림 (큰 잎일수록 크게)
CRINKLE_CM = 0.12       # 잔물결/큰 물결을 가르는 평활 폭 (cm) → 파장 약 0.75 cm보다 짧으면 잔물결
FINE_CM = 0.03          # 잔물결을 따라 잴 때의 평활 폭 (cm, 1.5 px 이상) — 픽셀 계단만 지움
PALETTE = [(0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167), (86, 180, 233), (213, 94, 0), (240, 228, 66)]


# ---------- 입력 ----------

def labels_from_png(path):
    """잎 라벨 이미지 (8/16비트 단일 채널 권장. 컬러 PNG면 R·G·B 조합을 값으로)."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"라벨 이미지를 읽을 수 없음: {path}")
    if img.ndim == 3:
        img = img[..., :3].astype(np.int32)
        img = img[..., 2] * 65536 + img[..., 1] * 256 + img[..., 0]
    return img.astype(np.int32)


def _rle_counts(seg):
    counts = seg["counts"]
    if not isinstance(counts, str):
        return list(counts)
    out, p = [], 0                       # pycocotools 압축 RLE (문자 하나에 6비트)
    while p < len(counts):
        x = k = 0
        more = True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(out) > 2:
            x += out[-2]
        out.append(x)
    return out


def rle_decode(seg):
    """COCO RLE(압축 문자열·숫자 목록 모두) → bool 마스크. 세로(열) 우선 순서, 0부터 시작."""
    h, w = seg["size"]
    flat = np.zeros(h * w, bool)
    pos = 0
    for i, n in enumerate(_rle_counts(seg)):
        if i % 2:
            flat[pos:pos + n] = True
        pos += n
    return flat.reshape(w, h).T


def iter_coco(path):
    """COCO JSON → (파일 이름, 라벨 이미지, {라벨 값: 잎 이름})을 사진 한 장씩 (긴 타임랩스도 메모리에 다 올리지 않음).
    잎 이름은 attributes.track_id(CVAT 추적) → 'L{track_id}'. 없으면 주석 id라 날짜끼리 이어지지 않는다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    anns = {}
    for ann in data["annotations"]:
        anns.setdefault(ann["image_id"], []).append(ann)
    for im in data["images"]:
        lab, names = np.zeros((im["height"], im["width"]), np.int32), {}
        for ann in anns.get(im["id"], []):
            name = f"L{(ann.get('attributes') or {}).get('track_id', ann.get('track_id', ann['id']))}"
            v = next((k for k, n in names.items() if n == name), len(names) + 1)
            names[v] = name
            seg = ann["segmentation"]
            if isinstance(seg, list):
                polys = [np.round(np.asarray(p, np.float64).reshape(-1, 2)).astype(np.int32) for p in seg if len(p) >= 6]
                cv2.fillPoly(lab, polys, v)
            else:
                lab[rle_decode(seg)] = v
        yield Path(im["file_name"]).name, lab, names


def labels_from_coco(path):
    """COCO JSON → {파일 이름: (라벨 이미지, {라벨 값: 잎 이름})}."""
    return {name: (lab, names) for name, lab, names in iter_coco(path)}


# ---------- 윤곽 ----------

def _resample_closed(cnt):
    """닫힌 윤곽을 1 px 간격으로 재표본."""
    p = cnt.reshape(-1, 2).astype(np.float64)
    c = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    n = max(int(round(s[-1])), 8)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]


def _smooth_closed(r, sig):
    """원형 가우시안 평활 (sig: 표본 간격 단위 = px)."""
    g = np.exp(-2 * (np.pi * sig * np.fft.fftfreq(len(r))) ** 2)
    return np.real(np.fft.ifft(np.fft.fft(r, axis=0) * g[:, None], axis=0))


def _perimeter(r):
    return float(np.hypot(*np.diff(np.vstack([r, r[:1]]), axis=0).T).sum())


def _waviness(r):
    """꺾인 각도 절댓값 합 ÷ 2π − 1. 단순 닫힌 곡선은 부호 있는 합이 ±2π라, 0을 넘는 만큼이 오목한 꺾임이다."""
    d = np.diff(np.vstack([r, r[:1]]), axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = np.angle(np.exp(1j * (np.roll(a, -1) - a)))
    return max(0.0, float(np.abs(turn).sum() / (2 * np.pi) - 1))


def outline_metrics(cnt, ppc=None, envelope=False):
    """solidity, convexity, waviness, crinkle, ruffle — 픽셀 계단에 휘둘리지 않게 평활한 윤곽으로 계산.
    물결은 크기로 둘로 나눈다 (아이스플랜트 잎은 단계마다 물결 크기가 다르다):
      crinkle 잔물결 = 파장이 약 0.75 cm보다 짧은 물결 (성숙·CAM 쪽 작은 잎의 꼬불꼬불)
      ruffle  큰 물결 = 그보다 길고 잎 전체 모양보다는 짧은 물결 (V4–5 C3 잎의 상추형 물결)
    envelope=True면 물결을 모두 지운 윤곽(넓이 보존)도 함께 돌려준다 (말림지수를 물결과 분리할 때 씀)."""
    r = _resample_closed(cnt)
    per = _perimeter(r)
    fine = max(1.5, FINE_CM * ppc) if ppc else max(1.0, SMOOTH_PERIM * per)
    light = _smooth_closed(r, max(1.0, SMOOTH_PERIM * per)).astype(np.float32)
    detail = _smooth_closed(r, fine).astype(np.float32)
    hull = cv2.convexHull(light)
    s_env = ENV_FRAC * np.sqrt(abs(cv2.contourArea(detail)))           # 잎 크기에 비례 (큰 물결까지 지움)
    s_mid = min(CRINKLE_CM * ppc, s_env) if ppc else s_env / 2
    mask, off = _raster(cnt, s_env)
    mid = _envelope(detail, _blurred_outline(mask, s_mid, fine) + off)
    env = _envelope(detail, _blurred_outline(mask, s_env, fine) + off)
    out = {
        "solidity": float(cv2.contourArea(light) / max(cv2.contourArea(hull), 1e-9)),
        "convexity": float(cv2.arcLength(hull, True) / max(_perimeter(light), 1e-9)),
        "waviness": _waviness(_smooth_closed(r, max(1.5, SMOOTH_TURN * per))),
        "crinkle": max(0.0, _perimeter(detail) / max(_perimeter(mid), 1e-9) - 1),
        "ruffle": max(0.0, _perimeter(mid) / max(_perimeter(env), 1e-9) - 1),
    }
    return (out, env) if envelope else out


def _raster(cnt, sig):
    """윤곽 → 흐리기 여유를 둔 마스크와 원래 좌표로 되돌릴 값."""
    p = cnt.reshape(-1, 2)
    pad = int(3 * sig) + 3
    lo = p.min(0) - pad
    m = np.zeros(tuple((p.max(0) - lo + pad + 1)[::-1]), np.uint8)
    cv2.drawContours(m, [(p - lo).astype(np.int32).reshape(-1, 1, 2)], -1, 1, -1)
    return m, lo.astype(np.float32)


def _blurred_outline(mask, sig, fine):
    """잎 마스크를 sig px로 흐리게 한 뒤 절반 밝기에서 다시 그린 윤곽 → sig보다 작은 물결·톱니가 지워진다.
    (윤곽선을 따라 평활하는 것과 달리 깊게 파인 톱니도 지운다.) fine px로 픽셀 계단만 다듬는다."""
    b = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sig) if sig > 0.3 else mask.astype(np.float32)
    cs, _ = cv2.findContours((b >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    return _smooth_closed(_resample_closed(c), fine).astype(np.float32)


def _envelope(fine, coarse):
    """잔물결을 지운 윤곽. 평활하면 윤곽이 오그라드니 넓이가 원래와 같도록 다시 키운다
    → crinkle = 원래 둘레 ÷ 이 윤곽 둘레 − 1 (매끈한 타원 ≈ 0, 해상도·회전과 무관)."""
    fine, coarse = np.asarray(fine, np.float32), np.asarray(coarse, np.float32)
    c = coarse.mean(0)
    k = np.sqrt(abs(cv2.contourArea(fine)) / max(abs(cv2.contourArea(coarse)), 1e-9))
    return (c + (coarse - c) * k).astype(np.float32)


def surface_texture(rgb01, mask, ppc):
    """표면 주름 그늘: 잎 안쪽(가장자리 0.5 mm 뺌)에서 1–5 mm 크기 밝기 변화의 강건한 표준편차 ÷ 평균 밝기.
    1 px 크기 반짝임(블래더 세포)은 가볍게 흐려 빼고, 5 mm보다 큰 밝기 기울기(잎 전체 그늘)도 뺀다."""
    y = np.asarray(rgb01, np.float32) @ np.float32([0.299, 0.587, 0.114])
    m = mask.astype(np.float32)
    e = max(2, int(round(0.05 * ppc)))
    inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2)).astype(bool)
    if inner.sum() < 50:
        return np.nan

    def blur(sig):                                              # 잎 안 픽셀만으로 흐리기 (배경이 섞이지 않게)
        return cv2.GaussianBlur(y * m, (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 1e-6)

    d = (blur(1.0) - blur(max(3.0, 0.5 * ppc)))[inner]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / max(float(y[inner].mean()), 1e-6))


# ---------- 중심선 ----------

def _zs_table():
    """Zhang–Suen 세선화: 이웃 8칸(북쪽부터 시계 방향 비트) 코드 → 지울지 여부."""
    t = np.zeros((2, 256), bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]
        p2, _, p4, _, p6, _, p8, _ = p
        b = sum(p)
        a = sum(p[i] == 0 and p[(i + 1) % 8] == 1 for i in range(8))
        if 2 <= b <= 6 and a == 1:
            t[0, code] = p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0
            t[1, code] = p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0
    return t


_ZS = _zs_table()


def thin(mask):
    """Zhang–Suen 세선화 → 1픽셀 두께 골격."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            code = (img[:-2, 1:-1] | img[:-2, 2:] << 1 | img[1:-1, 2:] << 2 | img[2:, 2:] << 3
                    | img[2:, 1:-1] << 4 | img[2:, :-2] << 5 | img[1:-1, :-2] << 6 | img[:-2, :-2] << 7)
            rem = (img[1:-1, 1:-1] == 1) & _ZS[step][code]
            if rem.any():
                img[1:-1, 1:-1][rem] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def _dijkstra(start, nodes):
    dist, prev = {start: 0.0}, {}
    pq = [(0.0, start)]
    while pq:
        d, (y, x) = heapq.heappop(pq)
        if d > dist[(y, x)]:
            continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y + dy, x + dx)
                if (dy or dx) and q in nodes:
                    nd = d + (1.4142135 if dy and dx else 1.0)
                    if nd < dist.get(q, np.inf):
                        dist[q], prev[q] = nd, (y, x)
                        heapq.heappush(pq, (nd, q))
    return max(dist, key=dist.get), prev


def _longest_path(skel, dt):
    """골격(나무 구조)의 가장 긴 경로 [x, y] — 잎 가운데에서 가장 먼 끝 → 그 끝에서 가장 먼 끝."""
    ys, xs = np.nonzero(skel)
    if len(ys) < 2:
        return None
    nodes = set(zip(ys.tolist(), xs.tolist()))
    i = int(np.argmax(dt[ys, xs]))
    u, _ = _dijkstra((int(ys[i]), int(xs[i])), nodes)
    v, prev = _dijkstra(u, nodes)
    path = [v]
    while path[-1] != u:
        path.append(prev[path[-1]])
    return np.array(path, np.float64)[:, ::-1]


def _arclen(p):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def _resample_open(p, step=1.0):
    s = _arclen(p)
    t = np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def _smooth_open(p, sig):
    """열린 곡선 가우시안 평활. 끝은 점대칭으로 늘려 직선 끝이 안쪽으로 당겨지지 않게 한다."""
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    if len(p) < len(k):
        return p
    g = np.exp(-0.5 * (k / sig) ** 2)
    g /= g.sum()
    n = len(k) // 2
    q = np.vstack([2 * p[0] - p[n:0:-1], p, 2 * p[-1] - p[-2:-n - 2:-1]])
    return np.stack([np.convolve(q[:, i], g, "valid") for i in range(2)], 1)


def _march(g, start, direction, step=0.25):
    """start에서 direction으로 잎 경계까지의 거리. g는 0–255로 보간된 마스크라, 50% 선을 화소보다 잘게 찾는다
    (이진 마스크에선 안·밖 화소 중심의 한가운데 = 화소 가장자리)."""
    d = np.arange(0, np.hypot(*g.shape), step)
    x = (start[0] + d * direction[0]).astype(np.float32)[None]
    y = (start[1] + d * direction[1]).astype(np.float32)[None]
    v = cv2.remap(g, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
    out = np.flatnonzero(v < 127.5)
    if not len(out):
        return float(d[-1])
    k = out[0]
    return 0.0 if k == 0 else float(d[k - 1] + step * (v[k - 1] - 127.5) / max(v[k - 1] - v[k], 1e-6))


def _unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def midline(mask):
    """구멍을 채운 잎 하나의 마스크 → (중심선 점 [x, y] px, 최대 폭 px).
    Zhang–Suen 골격은 비스듬한 도형에서 축이 몇 도 기울어지므로, 잎의 주축을 가로로 돌려 놓고 구한 뒤 되돌린다.
    큰 잎은 긴 변이 SKEL_MAX px가 되게 줄여서 계산한다(길이는 원래 크기로 환산)."""
    h, w = mask.shape
    s = min(1.0, SKEL_MAX / max(h, w))
    m = mask.astype(np.uint8) * 255
    if s < 1:
        m = cv2.resize(m, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_AREA)
    sx, sy = m.shape[1] / w, m.shape[0] / h
    mo = cv2.moments((m > 127).astype(np.uint8), True)
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    ang = 0.5 * np.degrees(np.arctan2(2 * mo["mu11"], mo["mu20"] - mo["mu02"]))
    size = 2 * int(np.ceil(max(np.hypot(px - cx, py - cy) for px in (0, m.shape[1]) for py in (0, m.shape[0])))) + 6
    A = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)            # 주축 → 가로 (무게중심이 가운데)
    A[:, 2] += (size / 2 - cx, size / 2 - cy)
    g = cv2.warpAffine(m.astype(np.float32), A, (size, size), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(g > 127.5)
    box = slice(ys.min() - 2, ys.max() + 3), slice(xs.min() - 2, xs.max() + 3)
    y0, x0 = box[0].start, box[1].start
    pts, wmax = _midline_aligned(g[box])
    pts = (pts + [x0, y0]) @ cv2.invertAffineTransform(A)[:, :2].T + cv2.invertAffineTransform(A)[:, 2]
    pts = np.c_[(pts[:, 0] + 0.5) / sx - 0.5, (pts[:, 1] + 0.5) / sy - 0.5]   # 축소 → 원래 좌표
    return pts, wmax / ((sx + sy) / 2)


def _midline_aligned(g):
    """골격의 가장 긴 경로를 1 px 간격으로 고르게 하고 평활한 뒤, 양 끝을 '끝 20% 구간 국소 반지름'만큼 잘라 내고
    끝 접선 방향으로 잎 경계까지 연장한다 (세선화가 깎은 끝과 끝의 잔가지를 함께 바로잡음). g: 0–255 마스크."""
    m = (g > 127.5).astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    path = _longest_path(thin(m), dt)
    pts = None
    if path is not None and len(path) > 2:
        p = _smooth_open(_resample_open(path), 2.0)
        s_ = _arclen(p)
        d = dt[np.clip(np.round(p[:, 1]).astype(int), 0, m.shape[0] - 1), np.clip(np.round(p[:, 0]).astype(int), 0, m.shape[1] - 1)]
        ra, rb = np.median(d[s_ <= 0.2 * s_[-1]]), np.median(d[s_ >= 0.8 * s_[-1]])
        k = min(1.0, 0.6 * s_[-1] / max(ra + rb, 1e-9))         # 짧은 골격이면 덜 자름
        keep = (s_ >= ra * k) & (s_ <= s_[-1] - rb * k)
        if keep.sum() >= 2:
            q = p[keep]
            qs = _arclen(q)
            ja = min(np.searchsorted(qs, max(3.0, ra)), len(q) - 1)
            jb = max(np.searchsorted(qs, qs[-1] - max(3.0, rb)), 0)
            da, db = _unit(q[0] - q[ja]), _unit(q[-1] - q[jb])
            pts = np.vstack([q[0] + _march(g, q[0], da) * da, q, q[-1] + _march(g, q[-1], db) * db])
    if pts is None:                                               # 둥근 잎: 주축 방향 현으로 대신
        ys, xs = np.nonzero(m)
        c = np.array([xs.mean(), ys.mean()])
        v = np.linalg.eigh(np.cov(np.c_[xs, ys].T))[1][:, -1]
        pts = np.vstack([c - _march(g, c, -v) * v, c, c + _march(g, c, v) * v])
    return pts, _max_width(g, pts)


def _max_width(g, pts):
    """중심선 각 점의 폭 = 그 점을 지나는 현 중 가장 짧은 것(수직 ±12°) → 그중 최댓값.
    수직 방향만 쓰면 중심선 방향이 조금만 틀어져도 비스듬한 현이 길게 잡혀서, 수직 현이 긴 쪽 25%만 각도를 바꿔 다시 잰다."""
    line = _resample_open(pts, 2.0)
    tan = np.gradient(line, axis=0)
    nrm = np.c_[-tan[:, 1], tan[:, 0]] / np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
    chord = lambda p, n: _march(g, p, n) + _march(g, p, -n)
    perp = np.array([chord(p, n) for p, n in zip(line, nrm)])
    best = 0.0
    for i in np.argsort(perp)[::-1][:max(5, len(perp) // 4)]:
        local = perp[i]
        for d in np.radians([-12, -6, 6, 12]):
            c, s = np.cos(d), np.sin(d)
            local = min(local, chord(line[i], np.array([c * nrm[i, 0] - s * nrm[i, 1], s * nrm[i, 0] + c * nrm[i, 1]])))
        best = max(best, local)
    return best


# ---------- 잎 하나 ----------

def _leaf(mask, others, ppc, rgb01, skip=None):
    """mask·others·rgb01·skip은 같은 크기의 잘라 낸 영역. 좌표는 그 영역 기준. skip: 색 평균에서 뺄 픽셀(반사 등)."""
    m = np.pad(mask.astype(np.uint8), 2)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [cnt], -1, 1, -1)
    area_px = float(filled.sum())
    frag = 1 - float((filled & m).sum()) / max(float(m.sum()), 1.0)
    mid, wmax = midline(filled.astype(bool))
    length = float(np.hypot(*np.diff(mid, axis=0).T).sum())
    ys, xs = np.nonzero(filled)
    shape, env = outline_metrics(cnt, ppc, envelope=True)
    env_mask = np.zeros_like(m)                                 # 잔물결을 지운 잎 → 꼬불꼬불과 상관없는 폭/길이
    cv2.fillPoly(env_mask, [np.round(env).astype(np.int32)], 1)
    env_len = float(np.hypot(*np.diff(midline(env_mask.astype(bool))[0], axis=0).T).sum()) if env_mask.any() else 0.0
    out = {
        "area": area_px / ppc ** 2,
        "length": length / ppc,
        "width_max": wmax / ppc,
        "width_mean": area_px / max(length, 1e-9) / ppc,
        "aspect": area_px / max(length, 1e-9) ** 2,
        "aspect_env": float(env_mask.sum()) / max(env_len, 1e-9) ** 2,
        **shape,
        "bend": max(0.0, 1 - float(np.hypot(*(mid[-1] - mid[0]))) / max(length, 1e-9)),
        "contact": 0.0,
        "frag": frag,
        "cx": float(xs.mean()) - 2, "cy": float(ys.mean()) - 2,
        "_mid": mid - 2, "_cnt": cnt.reshape(-1, 2) - 2,
    }
    if others is not None and others.any():
        tol = max(2, int(round(0.05 * ppc)))                    # 0.5 mm 안에 다른 잎이 있으면 '맞닿음'
        ring = filled & ~cv2.erode(filled, np.ones((3, 3), np.uint8))
        near = cv2.dilate(np.pad(others.astype(np.uint8), 2), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1,) * 2))
        out["contact"] = float((ring & near).sum() / max(ring.sum(), 1))
    if rgb01 is not None:
        cm = mask.astype(bool)
        if skip is not None and (cm & ~skip).sum() >= 10:      # 반사로 날아간 픽셀은 색에서 뺌 (거의 다면 그대로)
            cm = cm & ~skip
        pix = np.asarray(rgb01, np.float32)[cm]
        out.update(zip("Lab", srgb_to_lab_d50(pix).mean(0).tolist()))
        out.update(zip("RGB", (pix.mean(0) * 255).tolist()))
        hsv = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        out["dgci"] = float((((hsv[:, 0] - 60) / 60) + (1 - hsv[:, 1]) + (1 - hsv[:, 2])).mean() / 3)
        out["texture"] = surface_texture(rgb01, filled[2:-2, 2:-2], ppc)
    return out


def _box(ys, xs, shape, ppc):
    pad = max(3, int(round(0.05 * ppc)) + 2)                     # 맞닿음 판정 범위보다 넉넉히
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, shape[1])


def _finish(r, name, y0, x0, ys, xs, shape):
    r["cx"] += x0
    r["cy"] += y0
    r["_mid"] = r["_mid"] + [x0, y0]
    r["_cnt"] = (r["_cnt"] + [x0, y0]).astype(np.int32)
    r["edge"] = bool(ys.min() == 0 or xs.min() == 0 or ys.max() == shape[0] - 1 or xs.max() == shape[1] - 1)
    r["occluded"] = bool(r["contact"] > CONTACT_FLAG or r["frag"] > FRAG_FLAG or r["edge"])
    return {"leaf": name, **r}


def _fit_rgb(rgb01, shape):
    if rgb01 is None:
        return None
    rgb01 = np.asarray(rgb01, np.float32)
    if rgb01.shape[:2] != tuple(shape):
        rgb01 = cv2.resize(rgb01, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return rgb01


def measure_frame(labels, ppc, rgb01=None, names=None, min_area_cm2=0.05, skip=None):
    """라벨 이미지(잎마다 고유 값, 0 = 배경) → 잎별 지표 목록.
    names: {라벨 값: 잎 이름} (없으면 'L{값}'). rgb01: 보정된 사진(0–1, 크기가 다르면 맞춰 줄임).
    skip: 색 평균에서 뺄 픽셀 (라벨과 같은 크기 bool, 예: 햇빛 반사)."""
    labels = np.asarray(labels)
    rgb01 = _fit_rgb(rgb01, labels.shape)
    rows = []
    for v in np.unique(labels):
        if v == 0:
            continue
        ys, xs = np.nonzero(labels == v)
        if len(ys) / ppc ** 2 < min_area_cm2:
            continue
        y0, y1, x0, x1 = _box(ys, xs, labels.shape, ppc)
        sub = labels[y0:y1, x0:x1]
        r = _leaf(sub == v, (sub != 0) & (sub != v), ppc, None if rgb01 is None else rgb01[y0:y1, x0:x1],
                  None if skip is None else skip[y0:y1, x0:x1])
        rows.append(_finish(r, (names or {}).get(int(v), f"L{v}"), y0, x0, ys, xs, labels.shape))
    return rows


def measure_masks(masks, ppc, rgb01=None, names=None, min_area_cm2=0.05):
    """겹칠 수 있는 잎 마스크 목록 (모델 출력 그대로, N × H × W) → 잎별 지표. names: 잎 이름 목록."""
    masks = [np.asarray(m, bool) for m in masks]
    if not masks:
        return []
    shape = masks[0].shape
    rgb01 = _fit_rgb(rgb01, shape)
    rows = []
    for i, mk in enumerate(masks):
        ys, xs = np.nonzero(mk)
        if len(ys) / ppc ** 2 < min_area_cm2:
            continue
        y0, y1, x0, x1 = _box(ys, xs, shape, ppc)
        others = np.zeros((y1 - y0, x1 - x0), bool)
        for j, o in enumerate(masks):
            if j != i:
                others |= o[y0:y1, x0:x1]
        others &= ~mk[y0:y1, x0:x1]
        r = _leaf(mk[y0:y1, x0:x1], others, ppc, None if rgb01 is None else rgb01[y0:y1, x0:x1])
        rows.append(_finish(r, names[i] if names else f"L{i + 1}", y0, x0, ys, xs, shape))
    return rows


def leaf_color(name):
    """잎 이름 → 색 (같은 잎은 어느 사진·그래프에서나 같은 색). 'L3'처럼 번호가 있으면 번호 순서대로."""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    k = int(digits) - 1 if digits else zlib.crc32(str(name).encode())
    return PALETTE[k % len(PALETTE)]


def draw_leaves(rgb_u8, rows, scale=1.0, mid_lw=None):
    """윤곽(잎마다 색) + 중심선(흰색, 길이를 잰 선) + 잎 이름. 가림 의심 잎은 회색 윤곽. scale: 마스크 좌표 → 그림 좌표 배율.
    mid_lw: 중심선 굵기 (없으면 윤곽과 같음)."""
    img = np.ascontiguousarray(rgb_u8).copy()
    lw = max(1, img.shape[1] // 500)
    mid_lw = mid_lw or lw
    fs = max(0.45, img.shape[1] / 1600)
    for r in rows:
        col = (150, 150, 150) if r["occluded"] else r.get("color") or leaf_color(r["leaf"])
        cv2.polylines(img, [np.round(r["_cnt"] * scale).astype(np.int32).reshape(-1, 1, 2)], True, col, lw, cv2.LINE_AA)
        cv2.polylines(img, [np.round(r["_mid"] * scale).astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 255), mid_lw,
                      cv2.LINE_AA)
        org = (int(r["cx"] * scale) + 4, int(r["cy"] * scale) - 4)
        cv2.putText(img, r["leaf"], org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.putText(img, r["leaf"], org, cv2.FONT_HERSHEY_SIMPLEX, fs, col, lw, cv2.LINE_AA)
    return img
