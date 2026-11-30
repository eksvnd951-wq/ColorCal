"""폴더 일괄 처리: 읽기 → 차트 검출 → 모델 선택 → 보정 → 지표·저장."""
import io
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import dark, raw
from . import reference as ref
from .color import apparent_cct, delta_e_2000, linear_to_srgb, srgb_to_lab_d50, srgb_to_linear
from .correct import MODELS, PER_FRAME, Model, choose_model, evaluate, evaluate_joint, fit, valid_mask
from .detect import Detection, detect, sample_fixed, to_uint8
from .raw import RAW_EXT, rawpy

IMAGE_EXT = dark.IMAGE_EXT          # JPG·PNG·TIF·WebP (+ pillow-heif가 있으면 아이폰 HEIC). RAW는 raw.RAW_EXT
THUMB = 360
LUMA = np.array([0.2126, 0.7152, 0.0722])     # 선형 sRGB → 휘도 Y
LIGHT_FLAG = "차트 조명 불일치"                  # 경고 문구 앞부분 (앱에서 이 사진들을 거를 때 씀)
PLANT_MAP_W = 1000                              # 식물 번호 그림(plants_map.jpg) 한 장의 폭 px
MIN_PATCHES = 8                                 # 사진 한 장 모델(PER_FRAME)을 맞추려면 포화 안 된 칸이 이만큼 필요
JOINT_BAD = 6.0                                 # joint 보정 후 그 사진의 칸 평균 ΔE00이 이보다 크면 차트 값을 믿지 않음
SCALE_JUMP = 0.03                               # px/cm가 앞·뒤 사진(각 SCALE_SIDE장 중앙값) 모두와 이 비율 넘게 다르면 튐
SCALE_SIDE = 2                                  # (카메라 고정: 2차 시계열 사진끼리 ±1.9% 안, 튄 두 장은 +4.7%·+7.0%)
SHADE_WARN = 0.2                                # 차트 안 빛 기울기: 어느 칸이 가운데보다 이 비율 넘게 밝거나 어두우면 알림
MODE_STATUS = {"auto": "ok", "tracked": "tracked", "fixed": "fixed"}   # 검출 방식 → 상태
DETECT_PROPS = ("L_before", "img_w", "img_h", "brightness", "dark")   # analyze가 넣는 값. 나머지는 finalize가 매번 다시 계산


@dataclass
class Settings:
    method: str = "auto"              # auto 또는 correct.MODELS의 키
    detect_mode: str = "auto"         # auto(프레임마다 검출) / fixed(고정 좌표)
    fixed_quad: list = None           # fixed일 때 4점 [[x,y],...] (A1, F1, F4, A4 쪽 모서리 순)
    missing: str = "neighbor"         # 검출 실패 프레임: neighbor(가까운 프레임 보정 사용) / skip
    skip_dark: bool = True            # 너무 어두운(밤) 사진은 읽지 않고 건너뜀 (dark.py)
    prefer_raw: bool = True           # 같은 이름의 JPG와 RAW가 있으면 RAW 사용 (선형 센서 값, 하이라이트 여유)
    plant: bool = False               # 식물 면적·색 지표 계산(베타)
    plant_look: bool = True           # 저장 그림의 식물을 같은 날 빛이 고른 사진의 같은 식물 색에 맞춤 (look.py, plant 필요)
    exg_thr: float = 0.08
    n_plants: int = 0                 # 0이면 크기 기준을 넘는 덩어리 전부
    camera_height: float = 0.0        # 잎 높이 보정 (height.py): 바닥에서 카메라 렌즈까지 cm, 0이면 안 함
    chart_height: float = 0.0         # 바닥에서 차트 면까지 cm
    heights: list = None              # 잎 높이 표 (height.COLUMNS 열의 dict 목록)
    light_tol: float = 0.25           # 차트 조명 비율이 앞뒤 사진 중앙값에서 이만큼 벗어나면 경고
    out_format: str = "jpg"           # jpg / png / tif16
    jpeg_quality: int = 95
    suffix: str = "_cal"
    save_overlay: bool = True
    dl_pack: bool = False             # 딥러닝용 묶음(zip) 저장 (dlpack.py → 구글 드라이브 → Colab leafseg)
    dl_ppc: float = 40.0              # 묶음 사진의 px/cm (모든 사진을 같은 크기 기준으로)


@dataclass
class Frame:
    path: Path
    time: datetime = None
    exif: dict = field(default_factory=dict)
    det: Detection = None
    status: str = "fail"              # ok / tracked / fixed / neighbor / fail
    loo_by_kind: dict = field(default_factory=dict)
    de_before: np.ndarray = None
    model: Model = None
    model_from: str = ""              # neighbor일 때 빌려온 프레임 이름
    de_after: np.ndarray = None
    de_loo: np.ndarray = None
    props: dict = field(default_factory=dict)
    plants: list = field(default_factory=list)
    plant_split: tuple = None          # 분석 때 나눈 식물 라벨(PNG)과 이름 — 저장 그림에서 같은 나눔 (track.py)
    pots: list = None                  # 표에 넣은 식물의 화분 원 [(x, y, r) 사진 폭·높이 비율, r은 폭 비율] (track.pot_names)
    flags: list = field(default_factory=list)
    thumb_before: bytes = None
    thumb_after: bytes = None
    thumb_raw: np.ndarray = None      # RAW: 선형 센서 값(sRGB 인코딩) 축소판. 보정 모델은 이것에 적용한다
    thumb_clip: np.ndarray = None     # RAW: 축소판의 센서 포화 마스크

    @property
    def name(self):
        return self.path.name

    @property
    def is_raw(self):
        return self.path.suffix.lower() in RAW_EXT


# ---------- 읽기 ----------

def read_exif(path):
    if Path(path).suffix.lower() in RAW_EXT:
        return raw.read_exif(path)
    out = {}
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            dt = sub.get(36867) or ex.get(306)
            if dt:
                out["time"] = datetime.strptime(str(dt).strip(), "%Y:%m:%d %H:%M:%S")
            for key, tag in (("exposure_s", 33434), ("fnumber", 33437), ("iso", 34855), ("focal_mm", 37386)):
                if tag in sub:
                    out[key] = float(sub[tag])
            if 272 in ex:
                out["model"] = str(ex[272]).strip()
    except Exception:
        pass
    return out


def list_images(folder, prefer_raw=False):
    files = [p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith(".")]
    imgs = {p.stem: p for p in files if p.suffix.lower() in IMAGE_EXT}
    if rawpy is not None:
        for p in files:
            if p.suffix.lower() in RAW_EXT and (prefer_raw or p.stem not in imgs):
                imgs[p.stem] = p
    return sorted(imgs.values())


def no_chart_hint(frames):
    """차트를 한 장도 못 찾았을 때 덧붙일 안내. JPG만 있으면 RAW를 넣으라고 알린다."""
    if any(f.is_raw for f in frames):
        return ""
    return ("JPG만 있습니다. 노출이 높아 차트 밝은 칸이 하얗게 날아가면 JPG에서는 차트를 못 찾습니다. "
            "같은 이름의 RAW(ORF)를 같은 폴더에 넣고 다시 돌리세요.")


def _raw_view(lin, clip3, info):
    """보기용 RAW 그림(카메라 화이트밸런스로 현상). 포화 픽셀은 흰색으로 칠한다.
    포화되면 원래 색을 알 수 없고, 화이트밸런스를 곱하면 초록만 덜 커져 분홍·보라로 보이기 때문.
    (차트 검출은 raw.load의 그림을 그대로 쓴다.)"""
    img = raw.display(lin, info)
    img[np.asarray(clip3).any(-1)] = 255
    return img


def _apply_lin_img(model, lin, chunk=2_000_000):
    flat = np.asarray(lin, np.float32).reshape(-1, 3)
    out = np.empty(flat.shape, np.float32)
    for i in range(0, len(flat), chunk):
        out[i:i + chunk] = model.apply_lin(flat[i:i + chunk])
    return out.reshape(np.shape(lin))


def _over_white(ref_lin, clip, out):
    """센서는 포화되지 않았는데 보정 뒤 흰색(선형 1)을 넘은 픽셀 → 마스크. 그 픽셀은 out에 색상·채도를 지킨 채 가장 밝은
    채널이 1이 되게 눌러 담는다. 채널마다 1에서 자르면 빨강·초록만 잘려 해 든 초록 잎이 흰빛 노랑이 되고(ExG가 0 가까이),
    잎에서 빠져 하얀 얼룩으로 남았다 (TG-7 2차 11/22 15시: 센서 포화 184 px, 차트가 그늘이라 노출 배율 6배 →
    해 든 잎 R = G = 1.0, B 0.86; 오른쪽 가운데 포기 면적 183 cm², 같은 날 10–11시 208–213)."""
    peak = ref_lin.max(-1)
    over = (peak > 1.0) & ~clip
    if over.any():
        out[over] = linear_to_srgb(ref_lin[over] / peak[over, None])
    return over


def correct_raw(lin, clip3, info, model, ppc=None, quad=None, thr=0.08, recover=True):
    """선형 RAW → (보정 sRGB 0–1, 보정 선형값, 색을 모르는 포화 마스크, 잎 색으로 되살린 픽셀 마스크).
    ppc·quad는 이 그림 크기 기준. recover=True면 포화 픽셀을 이렇게 처리한다 (recover.py):
      1. 잎 위에서 한두 채널만 포화 → 남은 채널과 주변 잎 색으로 되살림. 잎 색이면 rec (잎 면적·그림에 씀).
      2. 그래도 하얀, 둘레의 60% 이상이 잎인 덩어리(세 채널 포화·반짝임)와 둘레 2 px 중 번져 밝은 픽셀 → 바로 옆 잎 색.
      3. 나머지 한두 채널 포화(펄라이트·반짝임) → 센서 값과 맞는 색 중 보정 후 가장 무채색에 가까운 색.
         그 둘레의 보라·분홍 번짐(렌즈 색수차, 포화 안 된 픽셀) → 같은 밝기의 무채색 쪽으로.
      4. 차트 창 → 규격(6×4)대로 칸을 나눠 칸마다 한 색 (chart_cell_colors): 포화 안 된 칸은 보정된 측정색,
         포화 칸은 살아 있는 채널은 그대로 두고 날아간 채널만 상대적으로 채움. 세 채널이 다 날아간 칸만 사실상 기준색.
    1–4는 보기용이라 색 지표에서는 '포화됐던 픽셀'로 뺀다 (plant_metrics). 세 채널이 다 포화된 2·4 밖 픽셀만 흰색.
    0. 센서는 안 포화됐는데 보정 뒤 흰색을 넘은 픽셀(차트가 그늘, 잎은 해: _over_white)은 색상을 지켜 눌러 담고, 잎 색이면
       rec에 넣는다 — 면적에는 넣고, 색은 눌러 담은 값이고 차트 흰 칸보다 밝아 보정식 범위 밖이라 색 지표에서는 뺀다.
    식물마다 같은 날 기준 사진에 맞추는 것(look.py)은 여기서 하지 않고 저장할 때 한다 (render_look)."""
    import cv2

    from .plant import chart_region, exg_mask, glare_on_leaf, leaf_mask
    from .recover import (BLOB_CM2, FILL_CM, FILL_ENCLOSED, HALO, PLANT_CM2, PLANT_REACH_CM, RADIUS_CM, defringe,
                          fill_from, model_white, neutral)
    from .recover import recover as recover_pixels
    clip3 = np.asarray(clip3, bool)
    clip = clip3.any(-1)
    ref_lin = _apply_lin_img(model, lin)
    out = linear_to_srgb(ref_lin).astype(np.float32)
    out[clip] = 1.0
    over = _over_white(ref_lin, clip, out)                # 0. 보정 뒤 흰색을 넘은 잎: 색상 지켜 눌러 담음
    over_leaf = over & exg_mask(out, thr) & ~chart_region(clip.shape, quad)
    rec = np.zeros(clip.shape, bool)
    if not recover or not clip.any():
        return out, ref_lin, clip, rec | over_leaf

    def put(mask, values):
        ref_lin[mask] = model.apply_lin(values)
        out[mask] = linear_to_srgb(ref_lin[mask])

    illum = model_white(model, info)
    sat = clip & ~chart_region(clip.shape, quad)          # 1·2는 차트(패드 둘레 포함) 밖에서만
    done = np.zeros(clip.shape, bool)                     # 2에서 채운 픽셀
    if ppc is not None and np.isfinite(ppc) and ppc > 0:
        leaf = leaf_mask(out, clip, quad, thr).astype(bool)          # 색을 빌려 올 잎 (포화 없음)
        n, lab, st, _ = cv2.connectedComponentsWithStats(sat.astype(np.uint8), connectivity=8)
        big = (st[:, cv2.CC_STAT_AREA] >= BLOB_CM2 * ppc ** 2) & (np.arange(n) > 0)
        att = glare_on_leaf(leaf, sat, ppc)                          # 잎에 붙은 포화 덩어리
        k, plab, pst, _ = cv2.connectedComponentsWithStats((leaf | att).astype(np.uint8), connectivity=8)
        plants = ((pst[:, cv2.CC_STAT_AREA] >= PLANT_CM2 * ppc ** 2) & (np.arange(k) > 0))[plab].astype(np.uint8)
        r = max(1, int(round(PLANT_REACH_CM * ppc)))                 # 포기 = 잎 + 잎에 붙은 포화 (많이 포화돼도 한 덩어리)
        near = cv2.dilate(plants, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        big &= np.bincount(lab[near], minlength=n) > 0             # 포기 가까이 있는 큰 덩어리만 (손·라벨은 빼기)
        target = att | big[lab]                                      # 잎에 붙은 덩어리 + 잎 전체가 포화된 큰 덩어리
        lin2, rec = recover_pixels(lin, clip3, leaf & ~over, target, illum, RADIUS_CM * ppc)   # 색은 잰 잎에서만
        if rec.any():
            put(rec, lin2[rec])
            rec[rec] = exg_mask(out[rec], thr)                       # 되살린 색이 잎 색인 것만 rec (흰 반사광은 아래 2·3)
        fill = glare_on_leaf(leaf | rec, sat & ~rec, ppc, FILL_ENCLOSED, FILL_ENCLOSED)   # 2. 잎에 둘러싸인 흰 덩어리
        if fill.any():                                   # 둘레 2 px 중 반짝임에 번져 그 자리 잎 색보다 밝은 픽셀도 함께
            near = cv2.dilate(fill.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (leaf | rec) & ~fill
            est = fill_from(lin2, fill | near, (leaf | rec) & ~near & ~over, FILL_CM * ppc)
            halo = near & (lin2.sum(-1) > HALO * est.sum(-1))
            put(fill | halo, est[fill | halo])
            done |= fill
    lin3, est = neutral(lin, clip3, clip & ~rec & ~done, model)    # 3. 펄라이트·반짝임 (차트 둘레 포함, 창은 4가 덮음)
    if est.any():
        put(est, lin3[est])
    fr, vals = defringe(ref_lin, lin, clip3, ppc, chart_region(clip.shape, quad))   # 밝은 알갱이 둘레 보라 번짐
    if fr.any():
        ref_lin[fr] = vals
        out[fr] = linear_to_srgb(vals)
    if quad is not None:
        _fill_chart(out, ref_lin, lin, clip3, quad, model)           # 4
    return out, ref_lin, clip & ~rec, rec | (over_leaf & ~clip)


def chart_cell_colors(lin, clip3, quad, model):
    """차트 24칸의 보정된 색 (선형 sRGB, reference.NAMES 순서). 칸 값은 칸 값 읽을 때와 같이 창을 정면으로 펴서
    칸 안쪽(가장자리 25% 제외)의 채널별 중앙값으로 잰다.
      - 포화 안 된 칸: 그 값을 보정한 색 (측정색).
      - 포화 칸 (칸 안 포화 픽셀 > correct.CENSOR인 채널): 살아 있는 채널은 측정값 그대로, 날아간 채널만 상대적으로 채운다.
        그 칸에서 기대하는 카메라 값 d = 기준색 @ W⁻¹ (이 사진의 보정식을 거꾸로)에 살아 있는 채널로 잰 밝기 t를 곱함
        (맞춤의 차트 채우기와 같은 생각). t는 날아간 채널이 모두 관측값(포화 수준) 이상이 되는 최소 밝기보다 작게
        두지 않는다 (작으면 몇 채널만 포화 수준에 머물러 화이트밸런스를 거치며 흰 칸이 분홍이 됨).
      - 세 채널이 다 날아간 칸: 잴 수 없어 t = 맞춤에서 나온 그 칸 자리의 빛(cell_light, 없으면 1) → 사실상 기준색.
    3×3이 아닌 모델은 거꾸로 풀 수 없어 포화 칸을 기준색으로 둔다."""
    from .correct import CENSOR
    from .detect import _cells, warp_chart
    q = np.float32(quad)
    cam = np.median(_cells(warp_chart(np.asarray(lin, np.float32), q)), axis=1).astype(np.float64)
    cl = _cells(warp_chart(np.asarray(clip3, np.float32), q)).mean(1) > CENSOR
    if model.kind not in ("linear", "wb"):
        return np.where(cl.any(1)[:, None], ref.REF_LIN, model.apply_lin(cam))
    Winv = np.linalg.pinv(np.asarray(model.W, np.float64)) if model.kind == "linear" else np.diag(1 / model.W)
    d = ref.REF_LIN @ Winv                                            # 칸별 기대 카메라 값
    num, den = (cam * d * ~cl).sum(1), (d * d * ~cl).sum(1)           # 살아 있는 채널로 잰 밝기
    t = np.ones(len(ref.NAMES)) if model.cell_light is None else np.array(model.cell_light, np.float64)
    t = np.where(den > 1e-12, num / np.maximum(den, 1e-12), t)
    lb = np.where(cl & (d > 1e-9), cam / np.maximum(d, 1e-9), 0).max(1)    # 날아간 채널이 관측값 이상이 될 최소 밝기
    filled = np.where(cl, np.maximum(cam, np.maximum(t, lb)[:, None] * d), cam)
    return model.apply_lin(filled)


def _fill_chart(out, ref_lin, lin, clip3, quad, model, margin=0.0):
    """차트 색칸 창을 규격(6×4)대로 칸으로 나눠, 칸마다 한 색으로 칠한다 (chart_cell_colors, out·ref_lin 제자리).
    픽셀마다 채우면 칸 격자가 실제 칸과 몇 px 어긋난 자리에 옆 칸 색이 섞여 보이므로, 칸 전체를 그 칸의 색 하나로.
    창 네 점에서 칸 격자를 사진에 투영한다 (margin칸만큼 가장자리 칸을 창 밖으로 늘릴 수 있음, 기본 0 = 검출한 창
    그대로). 기운 경계가 계단처럼 보이지 않게 픽셀을 4×4로 나눠 칠한 뒤 면적 평균한다(경계 1 px만 덮인 면적
    비율로 섞임, 선형광에서)."""
    import cv2

    from .detect import CELL, _DST
    col = chart_cell_colors(lin, clip3, quad, model).astype(np.float32)
    m = int(round(margin * CELL))
    grid = np.repeat(np.repeat(col.reshape(ref.ROWS, ref.COLS, 3), CELL, 0), CELL, 1)
    grid = np.pad(grid, ((m, m), (m, m), (0, 0)), mode="edge")
    H = cv2.getPerspectiveTransform(_DST + np.float32(m), np.float32(quad))          # 칸 격자 → 사진
    gh, gw = grid.shape[:2]
    c = cv2.perspectiveTransform(np.float32([[[0, 0]], [[gw, 0]], [[gw, gh]], [[0, gh]]]), H).reshape(-1, 2)
    h, w = clip3.shape[:2]
    x0, y0 = np.maximum(np.floor(c.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    k = 4                                                            # 픽셀당 4×4 부분 표본
    T = np.array([[k, 0, (k - 1) / 2 - k * x0], [0, k, (k - 1) / 2 - k * y0], [0, 0, 1]], np.float64) @ H
    size = (int(x1 - x0), int(y1 - y0))
    big = (size[0] * k, size[1] * k)

    def area(img):                                                   # 부분 표본 → 픽셀 면적 평균
        return cv2.resize(cv2.warpPerspective(img, T, big, flags=cv2.INTER_NEAREST), size, interpolation=cv2.INTER_AREA)
    vals = area(grid)                                                # 덮인 면적만큼 곱해진 색 (밖은 0)
    alpha = area(np.ones((gh, gw), np.float32))                      # 덮인 면적 비율
    sl = (slice(y0, y1), slice(x0, x1))
    paint = alpha > 0
    mixed = vals[paint] + (1 - alpha[paint])[:, None] * ref_lin[sl][paint]
    ref_lin[sl][paint] = mixed
    out[sl][paint] = linear_to_srgb(mixed)


def load_rgb(path, max_side=None):
    """보기용 RGB uint8. max_side를 주면 JPEG는 축소 디코딩으로 빠르게 읽는다.
    RAW는 카메라 화이트밸런스로 현상한 미리보기다(포화 픽셀은 흰색, 보정에는 load_float를 쓴다)."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        return _raw_view(*raw.load_lin(path, max_side))
    im = Image.open(path)
    if max_side:
        im.draft("RGB", (max_side, max_side))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(im)


def load_float(path, max_side=None):
    """보정 모델에 넣을 0–1 float (sRGB 인코딩). JPEG는 그대로, RAW는 현상하지 않은 선형 센서 값에 감마만 씌운 것."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        return raw.load(path, max_side)[1]
    return load_rgb(path, max_side).astype(np.float32) / 255


def corrected(path, model, max_side=None, ppc=None, quad=None, thr=0.08, recover=True):
    """→ (보정된 sRGB 0–1 이미지, 색을 알 수 없는 포화 마스크, 잎 색으로 되살린 픽셀 마스크). JPEG은 두 마스크가 None.
    RAW: ppc(px/cm)·quad(차트 네 점)는 차트 검출 그림 크기 기준. 포화 픽셀 처리는 correct_raw 참고
    (잎은 되살리거나 주변 잎 색으로 채우고, 차트 칸은 살아 있는 채널로 채우고, 나머지는 무채색으로 밝기만 맞춤).
    지표에서는 마스크로 뺀다."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        lin, clip3, info = raw.load_lin(path, max_side)
        k = info["scale"]
        out, _, clip, rec = correct_raw(lin, clip3, info, model, None if ppc is None else ppc * k,
                                        None if quad is None else np.asarray(quad) * k, thr, recover)
        return out, clip, rec
    return model.apply_srgb(load_rgb(path, max_side).astype(np.float32) / 255), None, None


def frame_scale(frame, frames=None):
    """보정·복원에 넘길 (px/cm, 차트 네 점) — 차트 검출 그림 크기 기준. 차트를 못 찾은 사진은 폴더 중앙값 px/cm."""
    ppc = frame.props.get("px_per_cm")
    if ppc is None or not np.isfinite(ppc):
        ppc = frames_ppc(frames) if frames else np.nan
    return ppc, (None if frame.det is None else frame.det.quad)


def _jpeg_bytes(arr, q=85):
    buf = io.BytesIO()
    Image.fromarray(to_uint8(arr)).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _mean_L(rgb_u8):
    return float(srgb_to_lab_d50(rgb_u8.reshape(-1, 3)[::7] / 255.0)[:, 0].mean())


def _neutral_cct(lin):
    m = ref.NEUTRAL.copy()
    m[[ref.NAMES.index("A4"), ref.NAMES.index("F4")]] = False   # 흰색(포화 위험)·검정(잡음) 제외
    return float(apparent_cct(lin[m].mean(0)))


# ---------- 1단계: 검출 + 모델별 LOOCV ----------

def analyze(folder, settings=None, progress=None):
    s = settings or Settings()
    paths = list_images(folder, s.prefer_raw)
    frames = []
    for p in paths:
        ex = read_exif(p)
        frames.append(Frame(p, ex.pop("time", None), ex))
    frames.sort(key=lambda f: (f.time or datetime.max, f.name))

    prev = None
    for i, f in enumerate(frames):
        if progress:
            progress(i / max(len(frames), 1) * 0.6, f"검출 {i + 1}/{len(frames)}: {f.name}")
        if s.skip_dark:                  # 밤 사진: 카메라 미리보기만 보고 건너뜀 (RAW를 현상하지 않음)
            try:
                small = dark.preview(f.path)
                f.props["brightness"] = dark.brightness(small)
            except Exception:
                small = None
            if small is not None and f.props["brightness"] < dark.DARK_MEAN:
                f.props["dark"] = True
                f.status = "dark"
                f.flags.append(dark.DARK_FLAG)
                f.thumb_before = _jpeg_bytes(load_thumb(small))
                continue
        if f.is_raw:                     # 보기용(차트 찾기) + 선형 센서 값(칸 값) + 채널별 센서 포화 마스크
            img, enc, clip = raw.load(f.path)
            f.thumb_raw = load_thumb_float(enc)
            f.thumb_clip = load_thumb(clip.any(-1).astype(np.uint8) * 255) > 0
        else:
            img, enc, clip = load_rgb(f.path), None, None
        f.thumb_before = _jpeg_bytes(load_thumb(img))
        f.props["L_before"] = _mean_L(load_thumb(img) if enc is None else to_uint8(f.thumb_raw))
        f.props["img_w"], f.props["img_h"] = img.shape[1], img.shape[0]
        if s.detect_mode == "fixed" and s.fixed_quad is not None:
            f.det = sample_fixed(img, s.fixed_quad, like=prev, sample=enc, clip=clip)
        else:
            f.det = detect(img, prev, sample=enc, clip=clip)
        if f.det is None:
            f.flags.append("차트 미검출")
            continue
        prev = f.det if f.det.mode == "auto" else prev
        f.status = MODE_STATUS[f.det.mode]
        f.de_before = delta_e_2000(srgb_to_lab_d50(f.det.rgb), ref.REF_LAB)
        enough = valid_mask(f.det.clip).sum() >= MIN_PATCHES
        for kind in PER_FRAME:            # 칸이 모자란 사진은 사진 한 장 모델로 맞출 수 없음 (joint만)
            f.loo_by_kind[kind] = float(np.nanmean(evaluate(f.det.rgb, f.det.clip, kind)[3])) if enough else np.nan
    return frames


def load_thumb_float(enc):
    """sRGB 인코딩 float 이미지 → 축소판. 밝기는 선형으로 평균한다(빛의 양을 지킴)."""
    import cv2
    h, w = enc.shape[:2]
    s = THUMB / max(h, w)
    small = cv2.resize(srgb_to_linear(enc).astype(np.float32), (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_AREA)
    return linear_to_srgb(small).astype(np.float32)


def load_thumb(img):
    h, w = img.shape[:2]
    s = THUMB / max(h, w)
    return np.asarray(Image.fromarray(img).resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS))


# ---------- 2단계: 모델 선택 + 보정 지표 ----------

def finalize(frames, settings=None, progress=None):
    s = settings or Settings()
    for f in frames:                     # 다시 계산할 때 이전 결과 초기화 (검출 결과는 유지)
        f.flags = [x for x in f.flags if x in ("차트 미검출", dark.DARK_FLAG)]
        f.model, f.model_from, f.plants, f.de_after, f.de_loo = None, "", [], None, None
        f.props = {k: v for k, v in f.props.items() if k in DETECT_PROPS}
        f.status = "dark" if f.props.get("dark") else "fail" if f.det is None else MODE_STATUS[f.det.mode]
    good = [f for f in frames if f.det is not None]
    if not good:
        return None, {}
    loo = {k: [f.loo_by_kind[k] for f in good] for k in PER_FRAME}
    joint = None
    if len(good) >= 2 and len({f.is_raw for f in good}) == 1:     # 폴더 전체 맞춤 (같은 종류 사진끼리만)
        chans = [f.det.clip_ch for f in good]                       # RAW: 포화 칸의 살아 있는 채널까지 씀
        joint = evaluate_joint([f.det.rgb for f in good], [f.det.clip for f in good],
                               chans if any(c is not None for c in chans) else None)
        loo["joint"] = [float(np.nanmean(x)) if np.isfinite(x).any() else np.nan for x in joint[2]]
    # 비교 표·자동 선택은 사진별 LOOCV의 평균 (한두 장에서 크게 틀리는 모델을 거름)
    med = {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in loo.items()}
    kind = choose_model(loo)[0] if s.method == "auto" else s.method
    if kind == "joint" and joint is None:
        kind = "linear"

    _rescale_window_frames(good)
    _steady_scale(good)
    ref_center = np.median([f.det.center for f in good], axis=0)    # 이동 판정 기준 = 전체 중앙값
    ref_ppc = float(np.median([f.det.px_per_cm for f in good]))
    joint_M = None if joint is None else joint[3]
    for i, f in enumerate(good):
        ok = valid_mask(f.det.clip)
        if kind == "joint":
            f.model, f.de_after, f.de_loo = joint[0][i], joint[1][i], joint[2][i]
            if f.model is not None and np.nanmean(f.de_after[ok]) > JOINT_BAD:
                f.model = None
                f.flags.append("차트 칸 값이 서로 안 맞음 (차트 반사·그늘 의심) — 보정 안 함")
        elif ok.sum() >= MIN_PATCHES:
            f.model = fit(f.det.rgb, f.det.clip, kind)
            _, _, f.de_after, f.de_loo = evaluate(f.det.rgb, f.det.clip, kind)
        n_clip = int((~ok).sum())
        if n_clip:
            used = kind == "joint" and f.det.clip_ch is not None
            f.flags.append(f"포화된 칸 {n_clip}개 ({'살아 있는 채널만 맞춤에 씀' if used else '맞춤에서 제외'})")
        if f.model is None:             # 자기 차트로 보정 못 함 → 보정 후 오차·크기 기준(px_per_cm)을 남기지 않음
            f.status, f.de_after, f.de_loo = "fail", None, None
            if not any(x.startswith("차트 칸 값") for x in f.flags):
                f.flags.append(f"포화되지 않은 칸 {int(ok.sum())}개뿐 — 보정 안 함")
            continue
        f.de_after = np.where(ok, f.de_after, np.nan)                 # 포화된 칸은 비교에서 뺀다
        lin = srgb_to_linear(f.det.rgb)
        before = lin @ joint_M if (f.is_raw and joint_M is not None) else lin   # RAW: 폴더 평균 화이트밸런스로 본 빛 색
        g = f.model.gains()
        f.props.update(
            gain_R=g[0], gain_G=g[1], gain_B=g[2], exposure_gain=float(np.mean(g)),
            wb_RG=g[0] / g[1], wb_BG=g[2] / g[1],
            cct_before=_neutral_cct(before), cct_after=_neutral_cct(f.model.apply_lin(lin)),
            px_per_cm=f.det.px_per_cm, scale_src=f.det.scale_src, fit_de=f.det.fit_de,
            card_x=float(f.det.center[0]), card_y=float(f.det.center[1]), n_clipped=n_clip)
        if f.model.cell_light is not None:  # 차트 안 빛 기울기 (맞춤에서 뺐음). 크면 차트 일부만 그늘
            shade = float(np.abs(f.model.cell_light - 1).max())
            f.props["chart_shade"] = shade
            if shade > SHADE_WARN:
                f.flags.append(f"차트 안 빛이 고르지 않음 (칸끼리 최대 ±{shade:.0%}, 그늘 경계 의심 — 기울기로 맞춤)")
        exp_ = f.exif.get("exposure_s", 0) * f.exif.get("iso", 0) / max(f.exif.get("fnumber", 0), 1e-6) ** 2
        if f.is_raw and exp_ > 0:        # 차트가 받은 빛의 세기 ∝ 1 / (보정 배율 × 노출). 폴더 중앙값 = 1로 나중에 맞춤
            f.props["light"] = 1.0 / (float(np.exp(np.mean(np.log(np.clip(g, 1e-9, None))))) * exp_)
        if f.det.fit_de > 6:
            f.flags.append("검출 신뢰도 낮음" if np.isfinite(f.det.fit_de) else "칸이 적어 이전 사진의 차트 위치로 읽음")
        diag = np.hypot(f.props["img_w"], f.props["img_h"])
        if (np.linalg.norm(f.det.center - ref_center) > 0.01 * diag
                or abs(f.det.px_per_cm / ref_ppc - 1) > 0.03):
            f.flags.append("카메라·카드 이동 의심")
    lights = [f.props["light"] for f in good if "light" in f.props]
    for f in good:
        if "light" in f.props:
            f.props["light_rel"] = f.props.pop("light") / float(np.median(lights))
    _check_chart_light([f for f in good if f.model is not None], s.light_tol)

    # 보정을 못 한 프레임: 시간상 가장 가까운 프레임의 보정을 빌림
    if s.missing == "neighbor":
        idx = [i for i, f in enumerate(frames) if f.model is not None]
        for i, f in enumerate(frames):
            if f.model is None and idx and f.status != "dark":      # 밤 사진은 빌리지 않고 건너뜀
                j = min(idx, key=lambda k: abs(k - i))
                f.model, f.model_from, f.status = frames[j].model, frames[j].name, "neighbor"
                f.flags.append(f"보정값 빌림: {frames[j].name}")

    tracker = None
    offs = {}                                     # 프레임 → (카메라 이동 x, y, 분석 그림 크기) — 화분 원 그리기용
    if s.plant:
        from .track import Tracker
        tracker = Tracker()                       # 식물 번호를 앞 사진 자리로 이어 붙임 (track.py) — 시간 순서로
    order =sorted(range(len(frames)), key=lambda j: (frames[j].time is None, frames[j].time or datetime.min, j))
    for i, f in enumerate(frames[j] for j in order):
        if progress:
            progress(0.6 + 0.4 * i / max(len(frames), 1), f"보정 지표 {i + 1}/{len(frames)}")
        if f.model is None:
            continue
        src = f.thumb_raw if f.thumb_raw is not None else np.asarray(Image.open(io.BytesIO(f.thumb_before))) / 255.0
        after = f.model.apply_srgb(src)
        if f.thumb_clip is not None:
            after[f.thumb_clip] = 1.0
        after = to_uint8(after)
        f.thumb_after = _jpeg_bytes(after)
        f.props["L_after"] = _mean_L(after)
        if s.plant:
            from . import look
            from .plant import plant_metrics
            ppc0, quad0 = frame_scale(f, frames)
            cor, clip, rec = corrected(f.path, f.model, 1200, ppc0, quad0, s.exg_thr)
            if clip is not None:            # RAW: 미리보기도 저장 사진처럼 (잎 채우기·차트 기준색). 밝기 L_after는 위 값 그대로
                f.thumb_after = _jpeg_bytes(load_thumb(to_uint8(cor)))
            k = cor.shape[1] / f.props["img_w"]
            quad = None if quad0 is None else quad0 * k
            f.plants, _, labels = plant_metrics(cor, ppc0 * k, quad, s.exg_thr, s.n_plants, clip=clip, recovered=rec,
                                                labels=True, tracker=tracker if np.isfinite(ppc0 * k) else None,
                                                time=f.time)
            f.plant_split = tracker.snapshot() if tracker is not None and np.isfinite(ppc0 * k) else None
            if f.plant_split is not None:
                offs[id(f)] = (float(tracker.off[0]), float(tracker.off[1]), cor.shape[1], cor.shape[0])
            if np.isfinite(ppc0 * k):                    # 식물 색 맞춤용 (저장 그림): 분포와 잎 자리
                look.stats(srgb_to_linear(cor), labels, f.plants, ppc0 * k, s.exg_thr, rec)
    if s.plant:
        from . import look
        from .height import apply as apply_heights
        if tracker is None or tracker.shape is None:
            from .plant import track_ids
            track_ids(frames)
        else:
            n = keep_potted(frames, tracker, offs)
            if progress:
                progress(1.0, f"화분 안 식물 {n}개만 표에 넣음" if n else "화분을 못 찾아 모든 식물을 표에 넣음")
        apply_heights(frames, s.camera_height, s.chart_height, s.heights)
        look.assign_targets(frames, look_reference)
    return kind, med


def keep_potted(frames, tracker, offs=None):
    """화분 안 식물만 표에 (track.Tracker.pot_names): 다른 개체(트레이 밖 모종, 매트, 화분 속 이끼)는 빼고
    번호를 화분 순서로 다시 붙인다. 저장 그림에서 쓰는 나눔(plant_split)의 이름도 같이. → 남긴 식물 수 (화분을 못 찾으면 0, 그대로)."""
    from .report import plant_key
    names, pots = tracker.pot_names()
    if not names:
        return 0
    for f in frames:
        if not f.plants and f.plant_split is None:
            continue
        f.plants = sorted((dict(p, id=names[p["label"]]) for p in f.plants if p.get("label") in names),
                          key=lambda p: plant_key(p["id"]))
        if f.plant_split is not None:
            f.plant_split = (f.plant_split[0], {k: names[k] for k in f.plant_split[1] if k in names})
        o = (offs or {}).get(id(f))
        if o is not None:
            ox, oy, W, H = o
            f.pots = [((x + ox) / W, (y + oy) / H, r / W) for x, y, r in pots]
    return len(names)


def look_reference(f):
    """식물 색의 기준이 될 수 있는 사진(look.py): 자기 차트로 보정, 차트 조명·차트 안 그늘 경고 없음.
    그 사진의 어떤 식물을 기준으로 쓸지는 식물마다 포화(반사) 비율로 다시 고른다 (look.REF_GLARE)."""
    if f.model is None or f.status not in ("ok", "tracked", "fixed") or light_flagged(f):
        return False
    return f.props.get("chart_shade", 0.0) <= SHADE_WARN


def render_look(f, cor, clip, rec, ppc, quad, s, raw_data=None):
    """저장 그림(보정 sRGB 0–1)의 식물을 같은 날 기준 사진의 같은 식물 색에 맞춘다 (look.py).
    raw_data = (선형 RAW, 채널별 포화, 정보, 모델): 있으면 기준 잎 자리 안의 포화된 잎(펄라이트 포화와 이어져 잎으로 안
    잡힌 해 든 잎 끝)도 잎으로 되살린다 (_leaf_glare_in_support).
    → (새 sRGB, 바뀐 픽셀 마스크, 그 픽셀의 선형값). 맞출 목표가 없으면 그대로."""
    from . import look
    from .plant import plant_metrics
    none = (cor, np.zeros(cor.shape[:2], bool), None)
    if not any("look_target" in p for p in f.plants) or ppc is None or not np.isfinite(ppc):
        return none
    prior = None
    if getattr(f, "plant_split", None) is not None:                # 분석 때 나눈 식물 자리를 그대로 (track.py)
        from .track import load_snapshot
        prior = load_snapshot(f.plant_split)
    plants, _, labels = plant_metrics(cor, ppc, quad, s.exg_thr, s.n_plants, clip=clip, recovered=rec, labels=True,
                                      prior=prior)
    look.match_plants(plants, f.plants, by_id=prior is not None)
    if not any("look_target" in p for p in plants):
        return none
    support = look.support_labels(plants, labels, ppc)            # 같은 날 기준 사진에서 그 식물 잎이 있던 자리
    tip_sup = look.support_labels(plants, labels, ppc, "look_tip_support")   # 다른 날 기준까지 (그늘진 잎 끝 찾기만)
    near = [p["label"] for p in plants if (p.get("look_hours") or 0) > 0]
    tips = look.with_shaded_tips(labels, cor, ppc, s.exg_thr, tip_sup, near)   # 너무 어두워 빠진 그늘진 잎 끝도 함께
    leaf = (tips > 0) & (labels == 0)                              # 확실한 잎: 더한 잎 끝·작은 구멍, 되살린 반사
    labels = tips
    if rec is not None:
        leaf |= np.asarray(rec, bool)
    if raw_data is not None and clip is not None:
        cor2, lab2 = _leaf_glare_in_support(cor, labels, support, clip, rec, raw_data, ppc)
        leaf = leaf | np.any(cor2 != cor, axis=-1) | ((lab2 > 0) & (labels == 0))
        cor, labels = cor2, lab2
    lin = srgb_to_linear(np.asarray(cor, np.float32))
    new = look.apply(lin, labels, plants, ppc, s.exg_thr, leaf)
    changed = np.any(new != lin, axis=-1)
    out = np.array(cor, np.float32, copy=True)
    out[changed] = linear_to_srgb(np.clip(new[changed], 0, 1))
    return out, changed, new


GLARE_R_CLIP = 0.3   # 기준 잎 자리 안 포화 덩어리를 잎으로 되살리는 조건: 빨강 채널까지 포화된 픽셀 비율이 이 이하
GLARE_3CH = 0.2      # 그리고 세 채널 다 포화된 픽셀 비율이 이 이하 (그보다 많으면 해 든 펄라이트)


def _leaf_glare_in_support(cor, labels, support, clip, rec, raw_data, ppc):
    """같은 날 기준 사진에서 잎이 있던 자리(support) 안의 '색을 모르는 포화 픽셀' 중 그 식물에 붙은 덩어리를 잎으로
    되살린다 (저장 그림만, 지표에는 안 씀). 해 든 잎 끝의 포화가 바로 옆 펄라이트 포화와 한 덩어리로 이어지면 둘레가
    대부분 흙이라 '잎에 붙은 반사'로 안 잡혀 무채색으로 채워졌다 — 갈색·분홍 얼룩 (TG-7 11/04 14시 가운데 줄 오른쪽 포기
    아래 잎 끝). 살아 있는 채널의 비로는 펄라이트와 가를 수 없어(초록만 포화: 파랑/빨강 0.67 대 0.77) 기준 사진의 잎 자리로 가른다.
    단 잎은 몇 시간 사이 조금 움직여, 옛 잎 자리에 드러난 해 든 펄라이트까지 되살리면 잎 둘레에 회녹색 돌이 박힌다
    (TG-7 11/03 12시 등). 해 든 펄라이트는 빨강까지 포화되고(덩어리의 빨강 포화 중앙값 1.0, 세 채널 포화 20–80%),
    잎 끝 반사는 초록만 포화된다(빨강 0.74, 세 채널 2%) — 덩어리의 빨강 포화가 GLARE_R_CLIP을 넘거나 세 채널 포화가
    GLARE_3CH를 넘으면 되살리지 않는다.
    되살리기는 recover.recover(남은 채널 + 주변 잎 색)로 하고, 세 채널이 다 포화된 곳은 주변 잎 색으로 채운다.
    이미 잎 색으로 채워졌는데 식물에 안 든 포화 덩어리(그 식물에 붙은 것)는 색은 그대로 두고 라벨에만 넣는다.
    → (고친 sRGB, 그 픽셀을 식물 번호에 넣은 라벨)."""
    import cv2

    from .recover import FILL_CM, RADIUS_CM, model_white, recover, smooth_color
    lin_cam, clip3, info, model = raw_data
    rgb = np.asarray(cor, np.float32)
    clip = np.asarray(clip, bool)
    green = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / (rgb.sum(-1) + 1e-6) > 0.08   # 이미 잎 색으로 채워짐

    def touching(mask):                                   # 그 식물(같은 번호)에 붙은 덩어리
        n, comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        near = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        ok = np.zeros(n, bool)
        ok[np.unique(comp[mask & (near > 0) & (near == support)])] = True
        return n, comp, ok

    # 잎 색(초록)으로 채워졌는데 식물에 안 든 포화(잎 가장자리 반사: 둘레가 흙이라 '잎에 붙은 반사'로 안 잡힘)는 라벨에만
    # 넣는다 — 빠지면 잎은 맞추고 그 자리만 그대로라 각진 밝은 조각이 남았다 (TG-7 11/04 12시)
    g = clip & green & (support > 0) & (labels == 0)
    if g.any():
        n, comp, ok = touching(g)
        ok[0] = False
        labels = np.where(ok[comp], support, labels)
    # 식물에 안 잡힌 포화, 또는 잡혔어도 무채색으로 채워진 포화(잎 가장자리 반사: 둘레의 잎이 60% 미만이라 잎 색으로 안 채움)
    cand = clip & (support > 0) & ((labels == 0) | (labels == support)) & ~green
    if not cand.any():
        return cor, labels
    n, comp, ok = touching(cand)
    c3 = np.asarray(clip3, bool)
    cnt = np.maximum(np.bincount(comp.ravel(), minlength=n), 1)
    r_clip = np.bincount(comp.ravel(), weights=c3[..., 0].ravel(), minlength=n) / cnt      # 빨강까지 포화된 비율
    all3 = np.bincount(comp.ravel(), weights=c3.all(-1).ravel(), minlength=n) / cnt        # 세 채널 다 포화된 비율
    ok &= (r_clip <= GLARE_R_CLIP) & (all3 <= GLARE_3CH)
    ok[0] = False
    cand = ok[comp]
    if not cand.any():
        return cor, labels
    src = (labels > 0) & ~np.asarray(clip, bool) & ~np.asarray(rec, bool)          # 그 식물의 센서가 직접 잰 잎 픽셀
    lin2, done = recover(lin_cam, clip3, src, cand, model_white(model, info), RADIUS_CM * ppc)
    out = np.array(cor, np.float32, copy=True)
    if done.any():
        out[done] = linear_to_srgb(np.clip(model.apply_lin(lin2[done]), 0, 1))
    rest = cand & ~done                                   # 세 채널 포화·가정이 안 맞는 픽셀: 주변 잎 색
    if rest.any():
        disp = srgb_to_linear(out)
        src2 = ((labels > 0) & ~np.asarray(clip, bool)) | done
        out[rest] = linear_to_srgb(np.clip(smooth_color(disp, src2, max(1.0, FILL_CM * ppc))[rest], 0, 1))
    return out, np.where(cand, support, labels)


def _chart_lum(det):
    """차트 무채색 칸(B4–E4, 포화 제외)의 '측정 휘도 ÷ 기준 휘도' 중앙값 = 차트가 받은 빛의 세기."""
    use = ref.NEUTRAL & (det.clip < 0.2)
    use[[ref.NAMES.index("A4"), ref.NAMES.index("F4")]] = False   # 흰색(포화 위험)·검정(잡음) 제외
    if not use.any():
        return np.nan
    y = srgb_to_linear(det.rgb[use]) @ LUMA
    return float(np.median(y / (ref.REF_LIN[use] @ LUMA)))


def _scene_lum(f):
    """차트(패드 포함)를 가린 장면 전체의 평균 휘도 (선형)."""
    import cv2
    thumb = f.thumb_raw if f.thumb_raw is not None else np.asarray(Image.open(io.BytesIO(f.thumb_before))) / 255.0
    y = srgb_to_linear(thumb) @ LUMA
    mask = np.ones(y.shape, np.uint8)
    q = f.det.quad * (thumb.shape[1] / f.props["img_w"])
    c = q.mean(0)
    cv2.fillPoly(mask, [((q - c) * 2.6 + c).astype(np.int32)], 0)
    return float(y[mask.astype(bool)].mean())


def _check_chart_light(good, tol, half=6):
    """차트가 장면과 같은 빛을 받는지 점검.
    비율 r = 차트 휘도 ÷ 장면 휘도는, 차트와 식물이 같은 빛을 받으면 조명이 바뀌어도 일정하다.
    앞뒤 ±half장의 중앙값과 비교하므로 식물이 자라 장면이 천천히 바뀌는 것은 넘기고,
    갑자기 생긴 그늘(사람·잎·구조물)이나 반사만 잡는다. 카메라가 고정돼 있을 때 의미가 있다."""
    r = np.array([_chart_lum(f.det) / max(_scene_lum(f), 1e-6) for f in good])
    for i, f in enumerate(good):
        win = r[max(0, i - half):i + half + 1]
        ratio = r[i] / np.nanmedian(win)
        f.props["chart_light"] = float(ratio)
        if len(good) >= 3 and np.isfinite(ratio) and abs(np.log(ratio)) > np.log(1 + tol):
            kind = "그늘 의심" if ratio < 1 else "반사·직사광 의심"
            f.flags.append(f"{LIGHT_FLAG} ×{ratio:.2f} ({kind})")


def light_flagged(f):
    return any(x.startswith(LIGHT_FLAG) for x in f.flags)


def _rescale_window_frames(good):
    """패드 외곽을 못 찾아 색칸 창으로 크기를 잰 프레임은, 같은 폴더에서 패드로 잰 프레임들의
    '창 px ÷ (px/cm)' 비율(= 이 카드의 실제 창 크기 cm)로 다시 계산한다."""
    from .detect import _sides
    pad = [f.det for f in good if f.det.scale_src == "pad"]
    if not pad:
        return
    cm_long = np.median([_sides(d.quad)[0] / d.px_per_cm for d in pad])
    cm_short = np.median([_sides(d.quad)[1] / d.px_per_cm for d in pad])
    for f in good:
        if f.det.scale_src == "window":
            long_, short = _sides(f.det.quad)
            f.det.px_per_cm = (long_ / cm_long + short / cm_short) / 2
            f.det.scale_src = "window(자가보정)"


def _steady_scale(good):
    """한 장만 튄 px/cm(차트 크기 기준)를 이웃 사진 값으로 바꾼다. 카메라가 고정이라 크기는 사진마다 거의 같은데,
    차트 일부가 그늘이거나 검출이 조금 어긋나면 창을 크게 재 그 사진의 식물 면적이 모두 작게 나왔다 (TG-7 2차 11/22 15시:
    36.38 대 그날 34.4–35.2 px/cm → 여섯 포기 모두 면적 −9%, 차트 그늘 0.32; 11/09 13시(DAT 0) +7% → −13%).
    시간 순서로 앞 SCALE_SIDE장 중앙값과 뒤 SCALE_SIDE장 중앙값 둘 다와 SCALE_JUMP 넘게 다를 때만 튐으로 보고, 둘 중 가까운 쪽
    값으로 바꾼다. 카메라를 옮긴 계단은 한쪽과는 맞아 그대로 둔다 (튐 바로 옆 사진이 튐에 끌려가지도 않음)."""
    order = sorted(good, key=lambda f: (f.time or datetime.min, f.name))
    v = np.array([f.det.px_per_cm for f in order], float)
    for i, f in enumerate(order):
        if not np.isfinite(v[i]):
            continue
        sides = [w[np.isfinite(w)] for w in (v[max(0, i - SCALE_SIDE):i], v[i + 1:i + 1 + SCALE_SIDE])]
        meds = [float(np.median(w)) for w in sides if len(w)]
        if not meds or any(abs(v[i] / m - 1) <= SCALE_JUMP for m in meds):
            continue
        med = min(meds, key=lambda m: abs(v[i] - m))
        f.flags.append(f"크기 기준(px/cm) 튐: {v[i]:.2f} → 이웃 사진 값 {med:.2f} (차트 그늘·검출 어긋남 의심)")
        f.det.px_per_cm = med
        f.det.scale_src = f"{f.det.scale_src}(이웃 사진 값)"


def frames_ppc(frames):
    v = [f.det.px_per_cm for f in frames if f.det is not None]
    return float(np.median(v)) if v else np.nan


# ---------- 미리보기·저장 ----------

def preview_pair(frame, max_side=1400, frames=None):
    before = load_rgb(frame.path, max_side=max_side)
    if frame.model is None:
        return before, None
    ppc, quad = frame_scale(frame, frames)
    return before, to_uint8(corrected(frame.path, frame.model, max_side, ppc, quad)[0])


def _raw_exif(f):
    """RAW에서 만든 보정 사진에 넣을 최소 EXIF (촬영 시각·카메라). leafseries 등이 시각을 읽는다."""
    ex = Image.Exif()
    if f.time:
        ex[306] = f.time.strftime("%Y:%m:%d %H:%M:%S")
    if f.exif.get("model"):
        ex[272] = f.exif["model"]
    return ex.tobytes()


def export(frames, kind, settings, out_dir, progress=None):
    from .report import write_csvs, write_html
    from .render import draw_overlay
    s = settings
    out = Path(out_dir)
    (out / "corrected").mkdir(parents=True, exist_ok=True)
    if s.save_overlay:
        (out / "overlays").mkdir(exist_ok=True)
    todo = [f for f in frames if f.model is not None]
    pack = None
    if s.dl_pack and todo:
        from .dlpack import Writer
        ref_ppc = frames_ppc(frames)
        pack = Writer(out / f"{todo[0].path.parent.name}_dl.zip", s.dl_ppc, ref_ppc)
    mapped = sorted((f for f in todo if s.plant and f.plants and getattr(f, "plant_split", None) is not None),
                    key=lambda f: (f.time is None, f.time or datetime.min))
    map_at = {id(f): k for k, f in enumerate(mapped[:1] + mapped[-1:] if len(mapped) > 1 else mapped)}
    map_img = {}                                  # 식물 번호 그림에 쓸 첫·마지막 사진 (작게 줄인 저장 그림)
    for i, f in enumerate(todo):
        if progress:
            progress(i / max(len(todo), 1), f"저장 {i + 1}/{len(todo)}: {f.name}")
        ppc, quad = frame_scale(f, frames)
        if f.is_raw:                             # 잎 위 한두 채널 포화는 되살리고, 알 수 없는 포화만 흰색
            lin, clip3, info = raw.load_lin(f.path)
            img = _raw_view(lin, clip3, info)
            cor, ref_lin, clip, rec = correct_raw(lin, clip3, info, f.model, ppc, quad, s.exg_thr)
        else:
            img, clip, rec = load_rgb(f.path), None, None
            cor = f.model.apply_srgb(img.astype(np.float32) / 255)
            ref_lin = None
        if s.plant and getattr(s, "plant_look", True):   # 식물을 같은 날 빛이 고른 사진의 같은 식물 색에 맞춤 (look.py)
            cor, changed, new = render_look(f, cor, clip, rec, ppc, quad, s,
                                            (lin, clip3, info, f.model) if f.is_raw else None)
            if ref_lin is not None and changed.any():
                ref_lin[changed] = new[changed]
        if id(f) in map_at:
            small = Image.fromarray(to_uint8(cor))
            small.thumbnail((PLANT_MAP_W, PLANT_MAP_W), Image.LANCZOS)
            map_img[map_at[id(f)]] = (f, np.asarray(small))
        if pack:
            pack.add(f, to_uint8(cor), f.props.get("px_per_cm") or ref_ppc,
                     f.status in ("ok", "tracked", "fixed") and not light_flagged(f))
        stem = f.path.stem + s.suffix
        exif = None
        if f.path.suffix.lower() in IMAGE_EXT:
            with Image.open(f.path) as im:
                ex = im.getexif()
                if ex:
                    ex[274] = 1                   # 읽을 때 방향대로 돌려 놓았으니(exif_transpose) 방향 태그는 '그대로'로
                    exif = ex.tobytes()
        elif f.is_raw:
            exif = _raw_exif(f)
        if s.out_format == "png":
            Image.fromarray(to_uint8(cor)).save(out / "corrected" / f"{stem}.png")
        elif s.out_format in ("tif16", "tif16lin"):
            import cv2  # 16비트 TIFF 저장. tif16lin = 감마 없는 선형값 (빛의 양에 정비례, 색 분석용)
            if s.out_format == "tif16lin":
                lin_cor = ref_lin if ref_lin is not None else _apply_lin_img(f.model, srgb_to_linear(img / 255))
                val = np.clip(lin_cor, 0, 1)
                if clip is not None:
                    val[clip] = 1.0              # 알 수 없는 포화 = 최댓값(65535)으로 표시
            else:
                val = np.clip(cor, 0, 1)
            arr16 = (val * 65535 + 0.5).astype(np.uint16)
            ok, buf = cv2.imencode(".tif", arr16[..., ::-1])
            (out / "corrected" / f"{stem}.tif").write_bytes(buf.tobytes())
        else:
            kw = {"exif": exif} if exif else {}
            Image.fromarray(to_uint8(cor)).save(out / "corrected" / f"{stem}.jpg", quality=s.jpeg_quality, **kw)
        if s.save_overlay and f.det is not None:
            draw_overlay(img, f.det).save(out / "overlays" / f"{f.path.stem}_chart.jpg", quality=85)
    write_csvs(frames, out)
    meta = {"model": kind, "model_name": MODELS.get(kind), "settings": asdict(s),
            "chart": {"pad_cm": [ref.PAD_LONG_CM, ref.PAD_SHORT_CM],
                      "window_cm": [ref.WINDOW_LONG_CM, ref.WINDOW_SHORT_CM]},
            "exported": datetime.now().isoformat(timespec="seconds")}
    (out / "settings.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    plant_map_jpg = None
    if map_img:                                   # 표의 P1, P2 …가 어느 식물인지: plants_map.jpg + 보고서
        from .render import plant_map, plant_map_sheet
        from .track import load_snapshot
        panels = []
        for k in sorted(map_img):
            f, small = map_img[k]
            when = f"{f.time:%m/%d %H:%M}  " if f.time else ""
            title = when + ("첫 사진 (번호 기준)" if k == 0 else "마지막 사진")
            panels.append(plant_map(small, load_snapshot(f.plant_split)[0], f.plants, title, PLANT_MAP_W, f.pots))
        buf = io.BytesIO()
        plant_map_sheet(panels).save(buf, "JPEG", quality=88)
        plant_map_jpg = buf.getvalue()
        (out / "plants_map.jpg").write_bytes(plant_map_jpg)
    write_html(frames, kind, out, s.light_tol, plant_map=plant_map_jpg)
    if pack:
        from .height import CSV_NAME
        from .report import latest
        pack.close([latest(out, "report", ".csv"), out / "settings.json", todo[0].path.parent / CSV_NAME])
    if progress:
        progress(1.0, "완료")
    return out
