"""바닥에 펼쳐 놓은 잎 사진 → 잎마다 떼어 번호를 매기고 잰다 (앱 '잎 스캔' 탭, python -m chartcal.leafscan).

잎(또는 줄기째 식물)을 종이·천·매트 같은 평평한 바닥에 펼쳐 놓고 위에서 찍은 사진용이다.
  1. 색·크기 기준: 사진에 차트가 있으면 차트로 색을 보정하고(사진 한 장 모델, LOOCV로 자동 선택) px/cm도 차트에서 잰다.
     잎 사진은 차트가 작게 찍히므로 원본 크기에서 찾고(CHART_SEARCH), 색칸 창 네 변을 반치폭 경계로 다시 잡는다
     (흐림만큼 창이 커 보여 px/cm가 몇 % 커지는 것을 막음. 아이폰 사진 2장에서 자 눈금과 0.7 % 차이).
     축소 그림에서 찾은 작은 창은 차트 둘레만 원본 크기로 다시 찾고(_zoom), 종잇조각이 많은 매트·보라 LED 조명에서도
     찾도록 후보와 판정을 넓혔다 (detect.py: 색 퍼짐 순 후보, DE_TINTED·ORIENT_MARGIN·TINT_SAT).
     차트가 없으면 색은 카메라 그대로(calibrated = 0, 차트 사진과 색을 비교하지 말 것), 크기는 사용자가 넣은 px/cm
     (원본 사진 기준. 자를 같이 찍어 이미지 뷰어로 재면 된다). 둘 다 없으면 잎 수·모양 비율·색만 낸다.
  2. 바닥: 사진에서 가장 흔한 색에서 시작해 바닥 L*a*b*를 위치마다 2차 곡면으로 맞춘다(조명이 한쪽으로 기울어도 따라감).
     바닥색으로 이어진 가장 넓은 판(매트·종이)의 볼록 껍질 안만 본다 → 판 밖의 콘크리트·통·상자·신발은 안 본다.
     사진 테두리에 닿은 덩어리(잘린 잎, 줄기로 테두리 밖까지 이어진 옆 포기)의 잎은 뺀다 (drop_edge).
  3. 잎 = 바닥 색과 다르고(ΔE가 임계값 초과, 기본 Otsu 자동) 잎 색(LEAF_HUES: 색상각 범위 + 최소 채도)인 픽셀.
     뿌리(갈색)·주황 종이·파란 가위·흰 라벨·은박·투명 테이프는 색에서 빠진다 (색 조명 보정 뒤 연두빛이 도는 흰 라벨은
     옅고 매끈해서 뺌: PAPER_C·PAPER_TEX). 잎 위 반사(하얗게 날아간 곳)와
     잎 안 잎맥·구멍(바닥색이 아닌 것)은 잎에 붙여 면적에 넣고, 반사는 색 평균에서 뺀다.
  4. 줄기 떼기·겹친 잎 나누기 — 세 단계:
     a. STEM_CM보다 가는 부분(줄기·잎자루)을 열림 연산으로 끊어 소엽을 하나씩 나누고, 끊으며 깎인 잎 가장자리는 되살린다.
     b. 맞닿은 잎(잘록한 목으로 이어짐): 거리변환 봉우리(내접원 중심)마다 씨앗을 두고 높은 곳부터 물 채우듯 넓힌다 —
        봉우리가 높이의 SPLIT_PROM 이상 솟아야 잎 한 장 (split_touching).
     c. 넓게 겹친 잎(봉우리가 하나로 합쳐짐): 두 잎 윤곽이 엇갈리는 곳에 생기는 오목점 두 개를 잇는 선 중 자른 두 조각이
        각각 더 볼록해지는(solidity가 CUT_GAIN 이상 느는) 선을 고르고, 그 사이를 사진의 밝기 경계(위에 놓인 잎 가장자리의
        그림자·윤곽)를 따라가는 최소 비용 경로로 자른다 (split_overlaps; Kumar 2006·Zafari 2015의 오목점 분할 + live-wire).
        조각마다 되풀이. 아래에 깔린 잎의 가려진 부분은 사진에 없으므로 그 잎 면적은 보이는 만큼만 잰다 (note: 다른 잎과 맞닿음). 남은 굵은 줄기 토막(길이 ÷ 평균 폭 > ELONG_MAX)은 뺀다. 잎은 분지로 묶는다
     (branches.py: 뿌리에서 줄기를 따라 같은 잎자루 끝에서 갈라지는 잎 = 한 분지).
  5. 번호: 잎마다 1, 2, 3, … — 뿌리가 찍혔으면 뿌리에서 가까운 분지부터(같은 분지 잎끼리 이어짐), 아니면 붙어 있던
     덩어리끼리 위 줄부터 왼쪽→오른쪽. 분지 번호는 compound 열 (번호 그림에는 안 씀).
  6. 지표: leaf.py와 같은 잣대 — 면적·길이·폭·모양(solidity·crinkle·ruffle 등)·색(L*a*b*·C*·h°·DGCI).
겹친 잎은 한 장으로 잡히니 떨어뜨려 놓을 것 (번호 그림과 note 열에서 확인).
"""
import argparse
import io
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import branches, raw
from .color import linear_to_srgb, srgb_to_lab_d50
from .correct import PER_FRAME, choose_model, evaluate, valid_mask
from .detect import DE_TINTED, _sides, detect, refine_window, sample_fixed, to_uint8
from .leaf import draw_leaves, leaf_color, measure_frame
from .pipeline import MIN_PATCHES, correct_raw, list_images, load_rgb
from .plant import JPEG_WHITE, chart_region, glare_on_leaf
from .raw import RAW_EXT
from .report import open_writable

WORK_SIDE = 2400          # 분할·측정 그림의 긴 변 (px). 0이면 원본 크기
REFINE_BELOW_PX = 150     # 색칸 창 긴 변이 이보다 작으면(칸 < 25 px) 흐림만큼 커 보이므로 창 경계를 다시 잡음
CHART_SEARCH = (1600, 3200)   # 차트 후보를 찾을 축소 크기 (작은 것부터; 잎 사진은 차트가 작아 1600에서 놓치기도 함)
ZOOM_REACH = 2.5          # 작은 창을 찾으면 중심에서 창 긴 변의 이 배수까지 원본 크기로 잘라 다시 찾음 (패드 밖 바닥까지 들어오게)
BG_SIDE = 600             # 바닥 색 곡면 맞춤용 축소 그림의 긴 변
BG_TOLS = (15.0, 10.0, 8.0)   # 바닥 픽셀로 볼 색 차이 (곡면을 다시 맞출 때마다 좁힘)
BG_BIN = (6.0, 4.0, 4.0)  # 바닥 시작 색(가장 흔한 색)을 셀 L*a*b* 칸 크기
L_WEIGHT = 0.5            # 바닥과의 색 차이에서 밝기 차 무게 (그림자·바닥 얼룩을 덜 잡게)
THR_RANGE = (8.0, 30.0)   # 자동(Otsu) 임계값을 이 범위로 묶음
# 잎 색: 색상각 h° 범위들과 픽셀 최소 채도 C*. 실측(아이폰, 검은 매트): 잎 h 100–125°·C 40–78, 노란 통 h 86–96°·C ≤ 25,
# 콘크리트 h 77–90°·C ≤ 20, 뿌리 h 65–75°, 주황 종이 h 50°, 가위 손잡이 h 260°
LEAF_HUES = {"green": ((97.0, 175.0),), "green_red": ((97.0, 175.0), (300.0, 360.0), (0.0, 30.0)), "any": ()}
HUE_NAMES = {"green": "초록 잎", "green_red": "초록 + 붉은 잎 (아이스플랜트 등)", "any": "색 무관 (바닥과 다르면 모두)"}
PX_CHROMA = 15.0          # 잎 색 픽셀의 최소 채도 (색상각 범위와 같이 봄)
STEM_CM = 0.8             # 이보다 가는 부분(줄기·잎자루)을 끊어 소엽을 나눔 (cm, 폭). 0 = 끔. 콩 원줄기 ≈ 0.6–0.7 cm
SPLIT_PROM = 0.35         # 붙은 잎 나누기: 거리변환 봉우리가 높이의 이 비율 이상 솟아 있어야 잎 한 장 (잎 안 물결은 안 나눔)
SPLIT_MIN_CM = 0.5        # 이보다 좁은(내접원 반지름 cm) 봉우리는 잎으로 세지 않음
SPLIT_SOLID = 0.92        # solidity가 이보다 큰 덩어리는 한 장으로 보고 나누지 않음
CUT_SOLID = 0.97          # 겹친 잎 자르기: solidity가 이보다 작은 덩어리만 (콩 잎 한 장 ≈ 0.97–0.99)
CUT_DEPTH_CM = 0.25       # 오목점 깊이 최소 (cm) — 잎 가장자리 톱니·물결은 무시
CUT_DEPTH_REL = 0.08      # 오목점 깊이 최소 (덩어리 등가 반지름 대비). 짝이 되는 반대쪽 오목점은 이것의 1/3이면 됨
                          # (한 잎이 다른 잎 위로 비스듬히 놓이면 한쪽만 깊게 패임)
CUT_GAIN = 0.03           # 자른 두 조각이 이만큼 이상 더 볼록해져야 자름 (solidity 증가)
CUT_MIN_FRAC = 0.12       # 작은 조각이 덩어리의 이 비율보다 작으면 안 자름
CUT_EDGE_W = 4.0          # 자르는 길: 밝기 경계가 없는 곳 한 걸음 비용 (경계 위 = 1)
CUT_DEPTH = 4             # 한 덩어리를 되풀이해 자르는 최대 횟수
ON_FLOOR = 0.5            # 둘레(0.3 cm 띠)의 이 비율 이상이 바닥 판이어야 잎 (판 가장자리의 통·상자 조각은 뺌)
ELONG_MAX = 6.0           # 길이 ÷ 평균 폭이 이보다 크면 줄기 토막으로 보고 뺌 (콩 소엽 ≈ 2, 아이스플랜트 잎 ≤ 4)
PAPER_C = 22.0            # 채도 C*가 이보다 낮고 (보라 LED 사진의 흰 라벨 11–21, 콩 잎 ≥ 23)
PAPER_TEX = 0.03          # 표면 무늬(texture)도 이보다 약하면 종이·라벨로 보고 뺌 (라벨 ≤ 0.021, 잎맥 있는 잎 0.023–0.27)
SOLID_WARN = 0.8          # solidity가 이보다 작으면 잎 여러 장이 붙었을 수 있음
CONTACT_WARN = 0.25       # 윤곽 중 다른 잎과 맞닿은 비율이 이보다 크면 경계가 불확실
MIN_CHROMA = 8.0          # 덩어리 채도 C* 중앙값이 이보다 낮으면 잎이 아님 (자·라벨·펜·그림자; '색 무관'일 때 주로 씀)
MIN_AREA_CM2 = 0.3        # 이보다 작은 덩어리는 티끌
MIN_AREA_PX = 200         # 크기 기준이 없을 때의 최소 덩어리 (px, 작업 크기)
GLARE_WARN = 0.3          # 잎 중 반사 비율이 이보다 크면 색 값을 덜 믿을 것
NOMINAL_CM = 30.0         # 크기 기준이 없을 때 모양 계산용으로 가정하는 사진 긴 변 길이 (cm, 결과 cm 값은 비움)
OVERLAY_SIDE = 1600       # 번호 그림의 긴 변
SIZE_COLS = ["area_cm2", "length_cm", "width_max_cm", "width_mean_cm", "crinkle", "ruffle"]   # 크기 기준이 있어야 하는 열
# 열 이름 → (표 제목, 뜻). 앱 표 머리말 도움말·데이터_열_설명.md와 같은 말
COLUMN_HELP = {
    "file": ("파일", "사진 파일 이름"),
    "leaf": ("잎 번호", "잎(소엽) 한 장마다 1, 2, 3, …. 뿌리가 찍혔으면 뿌리에서 줄기를 따라 가까운 분지부터 매기고 같은 분지 "
                     "잎끼리 번호가 이어짐. 뿌리가 없으면 붙어 있던 덩어리끼리, 위 줄부터 왼쪽→오른쪽"),
    "compound": ("분지", "같은 잎자루 끝에 달린 잎 묶음 번호 (1, 2, …; 콩은 분지 하나에 3장). 빈칸 = 생장점·어린 잎"),
    "base_cm": ("붙은 곳 거리 cm", "뿌리에서 줄기·잎자루를 따라 이 잎이 붙은 곳까지 길이 (뿌리가 없으면 빈칸)"),
    "use": ("사용", "1 = 그대로 써도 됨, 0 = note의 이유로 확인 필요"),
    "note": ("확인할 점", "사진 가장자리에 걸림 · 조각남 · 반사 많음(색 덜 믿을 것) · 다른 잎과 맞닿음(겹친 부분 면적 빠짐) · "
                         "잎 여러 장이 붙었을 수 있음 · 생장점·어린 잎 · 분지에 잎 n장"),
    "area_cm2": ("면적 cm²", "잎 면적. 잎 안 구멍·반사 자리까지 채워서 잼"),
    "length_cm": ("길이 cm", "중심선 길이. 굽은 잎도 중심선을 따라 잼"),
    "width_max_cm": ("최대 폭 cm", "가장 넓은 곳의 폭 (중심선 위 가장 큰 내접원 지름)"),
    "width_mean_cm": ("평균 폭 cm", "면적 ÷ 길이"),
    "aspect": ("가로세로 지수", "면적 ÷ 길이². 가늘고 길수록 작음"),
    "solidity": ("Solidity", "면적 ÷ 볼록껍질 면적. 가장자리가 오목하거나 갈라질수록 작음"),
    "convexity": ("Convexity", "볼록껍질 둘레 ÷ 윤곽 둘레. 가장자리가 구불구불할수록 작음"),
    "waviness": ("윤곽 굴곡", "윤곽이 꺾인 각도 합 ÷ 360° − 1. 볼록하면 0, 큰 물결·오목이 많을수록 큼"),
    "crinkle": ("잔물결 지수", "파장 0.75 cm 미만 잔물결을 따라 잰 둘레 ÷ 지운 둘레 − 1. 매끈한 잎 ≈ 0.01"),
    "ruffle": ("큰 물결 지수", "그보다 큰 물결(상추형)을 따라 잰 둘레 ÷ 지운 둘레 − 1"),
    "bend": ("휨", "1 − 양 끝 직선거리 ÷ 길이. 활처럼 휠수록 큼"),
    "L": ("명도 L*", "밝기 0 검정 – 100 흰색 (반사로 날아간 픽셀은 뺌)"),
    "a": ("적색도 a*", "빨강(+)–초록(-). 음수가 클수록 초록"),
    "b": ("황색도 b*", "노랑(+)–파랑(-). 클수록 노랑"),
    "C": ("채도 C*", "√(a*² + b*²). 색의 선명한 정도"),
    "h": ("색상각 h°", "atan2(b*, a*). 90° 노랑 – 180° 초록, 0°·360° 근처는 빨강"),
    "R": ("R", "보정된 sRGB 평균 (0–255)"), "G": ("G", "보정된 sRGB 평균 (0–255)"),
    "B": ("B", "보정된 sRGB 평균 (0–255)"),
    "dgci": ("암녹색지수 DGCI", "색상·채도·밝기로 계산한 짙은 녹색 정도, 0–1"),
    "texture": ("표면 주름", "잎 안 1–5 mm 크기 밝기 무늬 세기 ÷ 평균 밝기. 주름·꼬임이 지면 큼 (조명 영향 받음)"),
    "glare_frac": ("반사 비율", "잎 중 하얗게 날아간 픽셀 비율. 0.3 넘으면 색 값을 덜 믿을 것"),
    "calibrated": ("색 보정", "1 = 차트로 색 보정, 0 = 카메라 색 그대로 (차트 사진과 색 비교 금지)"),
    "px_per_cm": ("px/cm", "원본 사진 기준 크기 기준"),
    "cx": ("중심 x", "잎 중심 위치 (원본 사진 px)"), "cy": ("중심 y", "잎 중심 위치 (원본 사진 px)"),
    "n_leaves": ("찾은 잎 수", "찾은 잎(소엽) 수 (생장점·어린 잎 포함)"), "n_compound": ("분지 수", "같은 잎자루 끝 잎 묶음 수 (생장점·어린 잎 제외)"),
    "root": ("뿌리", "1 = 뿌리를 찾아 줄기를 따라 분지를 묶음, 0 = 뿌리 없음 (붙어 있던 덩어리마다 묶음)"), "total_area_cm2": ("찾은 잎 총 면적 cm²", "찾은 잎 면적 합 (잎이 아닌 것이 섞였으면 앱에서 골라 '고른 잎 총 면적'을 쓰세요)"),
    "mean_area_cm2": ("평균 면적 cm²", "잎 면적 평균"),
    "model": ("보정 모델", "차트 색 보정에 쓴 모델 (사진마다 LOOCV로 자동 선택)"),
    "dE00_LOOCV": ("ΔE00 (LOOCV)", "보정 후 차트 칸 평균 색 오차 (한 칸씩 빼고 맞춘 뒤 예측)"),
    "scale_src": ("크기 기준", "chart = 차트(패드 또는 색칸 창), manual = 입력한 px/cm, 빈칸 = 없음"),
    "floor_thr": ("바닥 임계값", "잎으로 본 바닥과의 색 차이 (ΔE, 자동이면 Otsu)"),
    "n_dropped": ("뺀 물체", "잎 색이지만 잎이 아니라고 뺀 덩어리(줄기 토막·마디·무채색 물체·종이 라벨·사진 밖으로 이어진 식물) 수"),
    "flags": ("경고", "차트 없음·크기 기준 없음 등"),
    "pick": ("잎으로 셈", "1 = 잎으로 골라 총 면적에 넣음, 0 = 잎이 아니라서 뺌 (앱 잎 표에서 고름. 엑셀에서 바꿔도 요약 시트가 다시 계산됨)"),
    "n_picked": ("고른 잎 수", "잎으로 고른(잎으로 셈 = 1) 잎 수"),
    "picked_area_cm2": ("고른 잎 총 면적 cm²", "잎으로 고른 잎 면적 합 = 그 사진 식물의 잎 면적 추정값"),
    "picked_mean_cm2": ("고른 잎 평균 면적 cm²", "잎으로 고른 잎 면적 평균"),
    "not_leaf": ("뺀 번호", "잎이 아니라고 뺀 잎 번호 (번호 그림의 회색 칠)"),
}
LEAF_COLS = ["file", "leaf", "compound", "use", "note", "area_cm2", "length_cm", "width_max_cm", "width_mean_cm", "aspect",
             "solidity", "convexity", "waviness", "crinkle", "ruffle", "bend", "L", "a", "b", "C", "h", "R", "G", "B",
             "dgci", "texture", "glare_frac", "base_cm", "calibrated", "px_per_cm", "cx", "cy"]


@dataclass
class Scan:
    path: Path
    rows: list = field(default_factory=list)       # 잎별 지표 (LEAF_COLS)
    info: dict = field(default_factory=dict)       # 사진 요약 (leaves_summary.csv 한 줄)
    overlay: bytes = b""                           # 번호 그림 JPEG
    draw_scale: float = 0.0                        # 작업 크기 좌표(잎 윤곽 _cnt) → 번호 그림 좌표

    @property
    def name(self):
        return self.path.name


# ---------- 1. 색·크기 기준 ----------

def find_chart(view, sample=None, clip=None):
    """원본 크기 사진에서 차트 찾기 → Detection (원본 좌표) 또는 None.
    작은 축소 크기부터 찾고, 창이 작게 찍혔으면(긴 변 < REFINE_BELOW_PX) 색칸 창 네 변을 다시 잡아(refine_window)
    칸을 다시 읽고 px/cm를 잰다 (패드 외곽으로 잰 px/cm는 그대로 둔다). 크고 선명한 차트는 원래 창이 이미 정확하다
    (합성 사진 80 px/cm: 원래 창 0.3 %, 다시 잡으면 −3 %)."""
    for wm in CHART_SEARCH:
        det = detect(view, sample=sample, clip=clip, work_max=wm)
        if det is not None:
            break
    else:
        return None
    small = _sides(det.quad)[0] < REFINE_BELOW_PX
    if small:
        det = _zoom(view, det, sample, clip)
    q = refine_window(view, det.quad) if small else None
    if q is not None:
        det = sample_fixed(view, q, det if det.scale_src == "pad" else None, "auto", sample, clip, accept=DE_TINTED) or det
    return det


def _zoom(view, det, sample=None, clip=None, reach=ZOOM_REACH):
    """축소 그림에서 찾은 작은 창은 네 점이 1–2 px(원본 4–7 px) 거칠어 창 경계 다시 잡기가 실패한다
    → 차트 둘레만 원본 크기로 잘라 다시 찾고 원본 좌표로 옮김. 못 찾으면 그대로."""
    h, w = view.shape[:2]
    c, r = det.quad.mean(0), reach * _sides(det.quad)[0]
    x0, y0 = max(0, int(c[0] - r)), max(0, int(c[1] - r))
    x1, y1 = min(w, int(c[0] + r) + 1), min(h, int(c[1] + r) + 1)
    cut = lambda a: None if a is None else a[y0:y1, x0:x1]
    d = detect(cut(view), sample=cut(sample), clip=cut(clip), work_max=max(y1 - y0, x1 - x0))
    if d is None:
        return det
    off = np.float64([x0, y0])
    return replace(d, quad=d.quad + off, pad_quad=None if d.pad_quad is None else d.pad_quad + off)


def _to_work(det, k):
    """원본 좌표 Detection → 작업 크기(×k) 좌표."""
    if det is None or k == 1:
        return det
    return replace(det, quad=det.quad * k, px_per_cm=det.px_per_cm * k,
                   pad_quad=None if det.pad_quad is None else det.pad_quad * k)


def _shrink(img, side, nearest=False):
    h, w = img.shape[:2]
    if not side or max(h, w) <= side:
        return img
    k = side / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    if nearest:                                         # 포화 마스크: 포화 화소가 섞인 픽셀은 포화 (raw.load_lin과 같음)
        return cv2.resize(img.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _fit_model(det, method):
    """→ (모델, 이름, LOOCV 평균 ΔE00). 포화 안 된 칸이 모자라면 (None, '', nan)."""
    if det is None or valid_mask(det.clip).sum() < MIN_PATCHES:
        return None, "", np.nan
    kinds = PER_FRAME if method == "auto" else [method]
    res = {k: evaluate(det.rgb, det.clip, k) for k in kinds}
    kind = choose_model({k: [np.nanmean(v[3])] for k, v in res.items()})[0] if method == "auto" else method
    return res[kind][0], kind, float(np.nanmean(res[kind][3]))


def calibrate(path, method="auto", work_side=WORK_SIDE):
    """사진 한 장 → dict(rgb=보정한(차트 없으면 카메라 그대로) sRGB 0–1, before=보정 전 uint8, glare=반사 bool,
    quad·ppc=작업 크기 기준 차트 네 점·px/cm(없으면 None·nan), k=작업 크기 ÷ 원본 크기, kind, de)."""
    path = Path(path)
    side = work_side or None
    if path.suffix.lower() in RAW_EXT:
        lin, clip3, rinfo = raw.load_lin(path)                         # 원본 크기에서 차트를 찾고 칸을 읽음
        det = find_chart(raw.display(lin, rinfo), linear_to_srgb(lin).astype(np.float32), clip3)
        full_w = lin.shape[1]
        lin, clip3 = _shrink(lin, side), _shrink(clip3, side, nearest=True)
        k = lin.shape[1] / full_w
        rinfo = {**rinfo, "scale": k}
        det = _to_work(det, k)
        before = raw.display(lin, rinfo)
        model, kind, de = _fit_model(det, method)
        if model is not None:
            rgb, _, clip, rec = correct_raw(lin, clip3, rinfo, model, det.px_per_cm, det.quad)
            glare = clip | rec
        else:
            rgb, glare = before.astype(np.float32) / 255, clip3.any(-1)
    else:
        full = load_rgb(path)
        det = find_chart(full)
        before = _shrink(full, side)
        k = before.shape[1] / full.shape[1]
        del full
        det = _to_work(det, k)
        model, kind, de = _fit_model(det, method)
        rgb = before.astype(np.float32) / 255
        glare = (rgb > JPEG_WHITE).all(-1)
        if model is not None:
            rgb = model.apply_srgb(rgb)
    return {"rgb": np.clip(rgb, 0, 1).astype(np.float32), "before": before, "glare": glare,
            "quad": None if det is None else det.quad, "ppc": np.nan if det is None else float(det.px_per_cm),
            "k": k, "kind": kind, "de": de}


# ---------- 2·3. 바닥과 잎 ----------

def _dist(lab, ref):
    d = lab - ref
    return np.sqrt((L_WEIGHT * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _poly(x, y):
    return [np.ones_like(x), x, y, x * x, x * y, y * y]


def _mode_color(lab):
    """L*a*b* 픽셀 → 가장 많은 칸(BG_BIN)의 평균 색."""
    q = np.floor(lab / np.float32(BG_BIN)).astype(np.int32)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    return lab[inv.ravel() == np.argmax(cnt)].mean(0)


def floor_distance(rgb01, exclude=None, lab=None):
    """→ 바닥 색과의 차이 지도 (H, W) float32. exclude: 바닥 맞춤에서 뺄 곳(차트). lab: rgb01의 L*a*b* (있으면 다시 안 셈)."""
    h, w = rgb01.shape[:2]
    s = min(1.0, BG_SIDE / max(h, w))
    hs, ws = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(rgb01, (ws, hs), interpolation=cv2.INTER_AREA) if s < 1 else rgb01
    ls = srgb_to_lab_d50(small.reshape(-1, 3)).astype(np.float32)
    ok = np.ones(len(ls), bool)
    if exclude is not None:
        ok = ~(cv2.resize(exclude.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0).ravel()
    yy, xx = np.mgrid[0:hs, 0:ws]
    A = np.stack(_poly(xx.ravel() / ws - 0.5, yy.ravel() / hs - 0.5), 1).astype(np.float32)
    coef = np.zeros((6, 3), np.float32)
    coef[0] = _mode_color(ls[ok])                     # 처음: 가장 흔한 색 (바닥이 사진 절반이 안 돼도 가장 넓은 면)
    for tol in BG_TOLS:
        bg = ok & (_dist(ls, A @ coef) < tol)
        if bg.sum() < 50:
            break
        coef = np.linalg.lstsq(A[bg], ls[bg], rcond=None)[0].astype(np.float32)
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    X, Y = np.meshgrid(xs, ys)
    surf = np.stack([sum(c * t for c, t in zip(coef[:, j], _poly(X, Y))) for j in range(3)], -1)
    if lab is None:
        lab = srgb_to_lab_d50(rgb01.reshape(-1, 3)).reshape(h, w, 3).astype(np.float32)
    return _dist(lab, surf).astype(np.float32)


def auto_threshold(d, ok=None):
    """바닥/잎 색 차이의 Otsu 임계값 (THR_RANGE로 묶음)."""
    v = d[ok] if ok is not None else d.ravel()
    v = v[:: max(1, v.size // 400_000)]
    u8 = np.clip(v * 4, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(t / 4, *THR_RANGE))


def leaf_colored(lab, hues, min_chroma=PX_CHROMA):
    """L*a*b* (H, W, 3) → 잎 색 픽셀 bool. hues: 색상각 범위들 (비면 모두 True)."""
    if not hues:
        return np.ones(lab.shape[:2], bool)
    C = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    ok = np.zeros(C.shape, bool)
    for lo, hi in hues:
        ok |= (h >= lo) & (h <= hi)
    return ok & (C >= min_chroma)


def floor_region(d, t, card):
    """바닥색으로 이어진 가장 넓은 판(매트·종이) → bool (H, W). 판 위 잎은 판의 구멍으로 남는다."""
    h, w = d.shape
    s = min(1.0, 800 / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    small = (cv2.resize(d, size, interpolation=cv2.INTER_AREA) <= t) |         (cv2.resize(card.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)   # 차트 패드는 판 위
    small = cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    if n <= 1:
        return np.ones((h, w), bool)
    v = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cv2.resize((lab == v).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def on_floor(labels, floor, ppc):
    """라벨마다 둘레 띠(0.3 cm) 중 바닥 판 비율 (0번은 0)."""
    n = int(labels.max()) + 1
    q = max(1, int(round(0.3 * ppc)))
    grown = cv2.dilate(labels.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2))
    ring = (grown > 0) & (labels == 0)
    ids = grown[ring].astype(np.int64)
    return np.bincount(ids, weights=floor[ring], minlength=n) / np.maximum(np.bincount(ids, minlength=n), 1)


def split_touching(labels, ppc, prom=SPLIT_PROM, min_cm=SPLIT_MIN_CM, solid=SPLIT_SOLID):
    """맞닿거나 겹친 잎을 거리변환 봉우리마다 나눈다 (워터셰드). 봉우리 = 내접원 중심; 높이의 prom 이상 솟은 것만
    (두 잎 사이 잘록한 곳에서 만남). solidity가 solid보다 큰 덩어리는 그대로."""
    out = labels.copy()
    nxt = int(labels.max()) + 1
    for v in range(1, int(labels.max()) + 1):
        ys, xs = np.nonzero(labels == v)
        if len(ys) < 50:
            continue
        y0, y1, x0, x1 = max(ys.min() - 2, 0), ys.max() + 3, max(xs.min() - 2, 0), xs.max() + 3
        m = (labels[y0:y1, x0:x1] == v).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts)
        if hull <= 0 or m.sum() / hull > solid:
            continue
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        seeds = _peaks(dist, prom, min_cm * ppc)
        if len(seeds) < 2:
            continue
        mk = np.zeros(m.shape, np.int32)
        for i, (y, x, rad) in enumerate(seeds, 1):
            cv2.circle(mk, (x, y), max(1, int(rad * 0.5)), i, -1)
        mk = _flood(mk * (m > 0), dist)
        sub = out[y0:y1, x0:x1]
        for i in range(2, len(seeds) + 1):
            sub[(mk == i) & (m > 0)] = nxt
            nxt += 1
    return out


def split_overlaps(labels, ppc, gray, solid=CUT_SOLID):
    """겹쳐 놓인 잎 나누기 (오목점 자르기). 두 잎이 겹치면 윤곽이 엇갈리는 곳마다 오목점이 생긴다.
    solidity가 solid보다 작은 덩어리마다: 깊은 오목점 두 개를 잇는 선 중 두 조각이 각각 더 볼록해지는 선을 고르고,
    그 사이를 사진의 밝기 경계(위에 놓인 잎 가장자리)를 따라 자른다 (_cut_path). 조각마다 되풀이 (최대 CUT_DEPTH번).
    gray: 작업 크기 밝기 (0–1)."""
    out = labels.copy()
    nxt = int(labels.max()) + 1
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    edge = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    for v in range(1, int(labels.max()) + 1):
        ys, xs = np.nonzero(labels == v)
        if len(ys) < 50:
            continue
        y0, y1, x0, x1 = max(ys.min() - 2, 0), ys.max() + 3, max(xs.min() - 2, 0), xs.max() + 3
        m = labels[y0:y1, x0:x1] == v
        parts = _cut_recursive(m, ppc, edge[y0:y1, x0:x1], solid, CUT_DEPTH)
        sub = out[y0:y1, x0:x1]
        for part in parts[1:]:
            sub[part] = nxt
            nxt += 1
    return out


def _solidity(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts)
    return float(m.sum() / hull) if hull > 0 else 1.0


def _cut_recursive(m, ppc, edge, solid, depth):
    """bool 덩어리 → 조각 목록 (bool, 같은 크기)."""
    s0 = _solidity(m)
    if depth <= 0 or s0 >= solid or m.sum() < 2 * MIN_AREA_PX:
        return [m]
    cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    if len(cnt) < 10:
        return [m]
    try:
        d = cv2.convexityDefects(cnt, cv2.convexHull(cnt, returnPoints=False))
    except cv2.error:                                   # 윤곽이 스스로 꼬인 경우
        return [m]
    if d is None:
        return [m]
    r_eq = np.sqrt(m.sum() / np.pi)
    need = max(CUT_DEPTH_CM * ppc, CUT_DEPTH_REL * r_eq)
    pts = [(cnt[f][0], dep / 256.0) for _, _, f, dep in d.reshape(-1, 4) if dep / 256.0 >= need / 3]
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (a, da), (b, db) = pts[i], pts[j]
            if max(da, db) < need:                       # 적어도 한쪽은 깊게 패여야
                continue
            L = float(np.hypot(*(a - b)))
            if L < 2 or L > 2.4 * r_eq:
                continue
            t = np.linspace(0, 1, max(8, int(L)))
            line = np.round(a[None] + t[:, None] * (b - a)[None]).astype(int)
            if m[line[:, 1], line[:, 0]].mean() < 0.9:   # 자르는 선이 덩어리 밖으로 나감
                continue
            pa = _split_by(m, line)
            if pa is None:
                continue
            gain = min(_solidity(pa[0]), _solidity(pa[1])) - s0
            if gain >= CUT_GAIN and (best is None or gain > best[0]):
                best = (gain, a, b)
    if best is None:
        return [m]
    path = _cut_path(m, edge, best[1], best[2], ppc)
    pa = _split_by(m, path) or _split_by(m, np.round(np.linspace(best[1], best[2], 50)).astype(int))
    if pa is None:
        return [m]
    return [q for part in pa for q in _cut_recursive(part, ppc, edge, solid, depth - 1)]


def _split_by(m, line):
    """선(점 목록 x, y)으로 덩어리를 둘로 → [조각1, 조각2] (선 픽셀은 가까운 조각으로) 또는 None."""
    line = np.asarray(line, np.float64)
    if len(line) >= 2:                                   # 양 끝을 3 px씩 밖으로 늘려 윤곽 너머까지 확실히 끊음
        ea = line[0] - line[min(3, len(line) - 1)]
        eb = line[-1] - line[max(-4, -len(line))]
        line = np.vstack([line[0] + 3 * ea / max(np.hypot(*ea), 1e-6), line, line[-1] + 3 * eb / max(np.hypot(*eb), 1e-6)])
    cut = np.zeros(m.shape, np.uint8)
    cv2.polylines(cut, [np.round(line).astype(np.int32).reshape(-1, 1, 2)], False, 1, 2)
    rest = (m & (cut == 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
    if n < 3:
        return None
    big = 1 + np.argsort(st[1:, cv2.CC_STAT_AREA])[::-1][:2]
    if st[big[1], cv2.CC_STAT_AREA] < CUT_MIN_FRAC * m.sum():
        return None
    lab2 = np.where(np.isin(lab, big), lab, 0).astype(np.int32)
    lab2, _ = _nearest(lab2, m)
    return [lab2 == big[0], lab2 == big[1]]


def _cut_path(m, edge, a, b, ppc):
    """오목점 a → b를 잇는 자르는 길: 덩어리 안, 두 점을 잇는 선에서 너무 멀지 않은 곳에서 밝기 경계(위 잎 가장자리)를
    따라가는 최소 비용 경로 (live-wire). 경계가 없으면 거의 직선."""
    from .branches import _dijkstra
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ab = (b - a).astype(float)
    L = max(np.hypot(*ab), 1.0)
    off = np.abs((xx - a[0]) * ab[1] - (yy - a[1]) * ab[0]) / L          # 선에서 떨어진 거리
    corridor = m & (off <= max(0.3 * L, 0.3 * ppc))
    e = edge / max(float(np.percentile(edge[m], 95)), 1e-6)
    cost = np.where(corridor, 1.0 + CUT_EDGE_W * (1.0 - np.clip(e, 0, 1)), 0.0)
    for (x, y) in (a, b):                               # 오목점은 윤곽 위(덩어리 가장자리)라 길이 시작되게 열어 둠
        cost[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = np.maximum(cost[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2], 1.0)
    D = np.full(h * w, np.inf)
    G = np.zeros(h * w)
    pred = np.full(h * w, -1, np.int64)
    _dijkstra(cost, [int(a[1]) * w + int(a[0])], D, G, pred)
    q = int(b[1]) * w + int(b[0])
    if not np.isfinite(D[q]):
        return np.round(np.linspace(a, b, 50)).astype(int)
    out = []
    while q >= 0:
        out.append((q % w, q // w))
        q = pred[q]
    return np.array(out[::-1])


def _flood(mk, dist, steps=48):
    """씨앗 라벨을 거리변환이 높은 곳부터 낮은 곳으로 물 채우듯 넓힌다 (워터셰드: 두 잎은 잘록한 곳에서 만남).
    cv2.watershed는 색 차이로 넓혀 매끈한 거리 지도에서는 네모나게 퍼지므로 쓰지 않는다."""
    mk = mk.copy()
    inside = dist > 0
    k = np.ones((3, 3), np.uint8)
    for lv in list(np.linspace(float(dist.max()), 0, steps)[1:]) + [-1.0]:
        allowed = (dist > lv) & inside
        while True:
            grown = cv2.dilate(mk.astype(np.float32), k).astype(np.int32)
            new = allowed & (mk == 0) & (grown > 0)
            if not new.any():
                break
            mk[new] = grown[new]
    return mk


def _peaks(dist, prom, min_r, steps=24):
    """거리변환의 봉우리 [(y, x, 높이)]: 높이 min_r 이상이고, 더 높은 봉우리와 이어지기 전까지 높이의 prom 이상 솟은 것.
    수위를 위에서부터 내리며 덩어리가 합쳐질 때 낮은 쪽이 솟았던 높이를 잰다 (지속성)."""
    top = float(dist.max())
    if top < min_r:
        return []
    alive = []                                          # [y, x, 높이]
    for lv in np.linspace(top, 0.2 * min_r, steps)[1:]:
        n, lab = cv2.connectedComponents((dist > lv).astype(np.uint8), connectivity=8)
        groups = {}
        for pk in alive:
            groups.setdefault(int(lab[pk[0], pk[1]]), []).append(pk)
        for g in groups.values():                       # 합쳐짐: 가장 높은 것은 남고, 덜 솟았던 것은 지움
            g.sort(key=lambda p: -p[2])
            for pk in g[1:]:
                if pk[2] - lv < prom * pk[2]:
                    alive.remove(pk)
        for c in range(1, n):
            if c not in groups:                         # 새 봉우리
                yy, xx = np.nonzero(lab == c)
                j = int(np.argmax(dist[yy, xx]))
                if dist[yy[j], xx[j]] >= min_r:
                    alive.append([int(yy[j]), int(xx[j]), float(dist[yy[j], xx[j]])])
    return [tuple(p) for p in alive]


def _holes(mask):
    """덩어리 안에 갇힌 구멍 bool."""
    pad = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(pad, None, (0, 0), 0)                 # 바깥과 이어진 바닥 → 0, 남은 1 = 구멍
    return pad[1:-1, 1:-1].astype(bool)


def cut_stems(fg, r):
    """r px보다 가는 부분(폭 < 2r: 줄기·잎자루)을 끊어 나눈 → (라벨 int32, 잎 몸통 bool = 열림 연산 결과).
    끊으며 깎인 잎 가장자리는 r + 1 px 안에서 가장 가까운 덩어리로 되살린다 (잎 끝·톱니가 그대로 남음).
    fg 중 잎 몸통이 아닌 곳 = 줄기·잎자루·작은잎자루 (branches.py가 이 길을 따라 겹잎을 묶음)."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, ker)
    n, lab = cv2.connectedComponents(core, connectivity=8)
    if n <= 1:
        return lab, core > 0
    lab, dist = _nearest(lab, fg > 0)
    return np.where(dist <= r + 1, lab, 0).astype(np.int32), core > 0


def _nearest(lab, mask):
    """mask 안에서 라벨이 0인 픽셀에 가장 가까운 라벨을 준다 → (라벨, 그 라벨까지 거리). mask 밖은 0."""
    seed = lab > 0
    if not seed.any():
        return np.zeros_like(lab), np.full(lab.shape, np.inf, np.float32)
    dist, near = cv2.distanceTransformWithLabels((~seed).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(seed.sum()) + 1, np.int32)      # PIXEL: 라벨 있는 픽셀마다 래스터 순서로 1, 2, … (맞닿은 조각도 안 섞임)
    lut[1:] = lab[seed]
    return np.where(mask, lut[near], 0).astype(np.int32), dist


def segment(rgb01, glare, quad=None, ppc=np.nan, thr=None, min_area_cm2=MIN_AREA_CM2, min_chroma=MIN_CHROMA,
            hues="green", stem_cm=STEM_CM, floor_only=True, drop_edge=True):
    """→ dict(labels=잎 후보 라벨 int32 (0 = 없음, 번호는 아직 임의), pieces=줄기 떼기 전 덩어리 라벨,
    dropped=[(윤곽, 이유)], thr=쓴 임계값, roi=본 영역 bool). ppc: 작업 크기 px/cm (없으면 nan).
    drop_edge: 사진 테두리에 닿은 덩어리(줄기로 이어진 식물 전체)의 잎은 뺌 — 잘려서 온전하지 않음."""
    h, w = rgb01.shape[:2]
    card = chart_region(rgb01.shape, quad) if quad is not None else np.zeros((h, w), bool)
    lab = srgb_to_lab_d50(rgb01.reshape(-1, 3)).reshape(h, w, 3).astype(np.float32)
    d = floor_distance(rgb01, card, lab)
    t = auto_threshold(d, ~card) if not thr else float(thr)
    floor = floor_region(d, t, card) if floor_only else np.ones((h, w), bool)
    roi = floor | _holes(floor)                         # 판과 판 위에 놓인 것 (번호 그림에서 밖은 어둡게)
    ok = ~card
    has_scale = np.isfinite(ppc) and ppc > 0
    ppc_m = ppc if has_scale else max(h, w) / NOMINAL_CM
    fg = (d > t) & ok & leaf_colored(lab, LEAF_HUES[hues])
    fg |= glare_on_leaf(fg, glare & ok, ppc_m)          # 잎 위 반사(바닥처럼 하얀 곳)를 잎에 붙임
    fg |= _holes(fg) & ok & ((d > t) | glare)           # 잎 안 잎맥·반사 (바닥색 구멍은 그대로)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, pieces = cv2.connectedComponents(fg, connectivity=8)
    r = int(round(stem_cm * ppc_m / 2)) if stem_cm > 0 else 0
    labels, core = cut_stems(fg, r) if r >= 1 else (pieces.astype(np.int32), fg > 0)
    labels = split_touching(labels, ppc_m)
    labels = split_overlaps(labels, ppc_m, lab[..., 0] / 100.0)
    n = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=n)
    C = np.hypot(lab[..., 1], lab[..., 2])
    sel = (labels > 0) & ~glare
    chroma = np.bincount(labels[sel], weights=C[sel], minlength=n) / np.maximum(np.bincount(labels[sel], minlength=n), 1)
    min_px = min_area_cm2 * ppc ** 2 if has_scale else MIN_AREA_PX
    keep = area >= min_px
    if floor_only:
        keep &= on_floor(labels, floor, ppc_m) >= ON_FLOOR
    keep[0] = False
    dropped = []
    out = np.zeros(n, bool)
    if drop_edge:                                       # 사진 밖으로 이어진 덩어리(가장자리 식물·잘린 잎)의 잎은 모두 뺌
        edge = np.zeros(int(pieces.max()) + 1, bool)
        edge[np.r_[pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]]] = True
        edge[0] = False
        sel = labels > 0
        lv, pv = labels[sel], pieces[sel]
        cnt = np.bincount(lv, minlength=n)
        out = np.bincount(lv, weights=edge[pv], minlength=n) > 0.5 * np.maximum(cnt, 1)   # 잎이 주로 속한 덩어리 기준
    for v in np.nonzero(keep & ((chroma < min_chroma) | out))[0]:
        cnts, _ = cv2.findContours((labels == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        why = "사진 밖으로 이어짐" if out[v] else f"무채색 (C* {chroma[v]:.0f})"
        dropped.append((max(cnts, key=cv2.contourArea).reshape(-1, 2), why))
        keep[v] = False
    labels = np.where(keep, np.arange(n), 0)[labels].astype(np.int32)
    return {"labels": labels, "pieces": pieces, "dropped": dropped, "thr": t, "roi": roi, "fg": fg > 0, "lab": lab,
            "floor": roi & ~card, "core": core, "objects": d > t}


def reading_order(items):
    """[(값, (cx, cy), 높이)] → 값 목록: 위 줄부터, 줄 안에서는 왼쪽부터. 중심 높이 차가 잎 높이 중앙값의 절반 안이면 같은 줄."""
    if not items:
        return []
    tol = 0.5 * float(np.median([h for _, _, h in items]))
    rows = []
    for v, (cx, cy), _ in sorted(items, key=lambda t: t[1][1]):
        if rows and cy - np.mean([c[1] for _, c in rows[-1]]) < tol:
            rows[-1].append((v, (cx, cy)))
        else:
            rows.append([(v, (cx, cy))])
    return [v for r in rows for v, _ in sorted(r, key=lambda t: t[1][0])]


# ---------- 4·5. 한 장 · 폴더 ----------

def scan(path, method="auto", manual_ppc=0.0, thr=None, min_area_cm2=MIN_AREA_CM2, min_chroma=MIN_CHROMA,
         work_side=WORK_SIDE, hues="green", stem_cm=STEM_CM, floor_only=True, group=True, drop_edge=True):
    """사진 한 장 → Scan. manual_ppc: 차트가 없을 때 쓸 px/cm (원본 사진 기준, 0이면 없음).
    hues: LEAF_HUES 키 (잎 색 범위). stem_cm: 이보다 가는 줄기·잎자루를 끊음 (0 = 안 끊음).
    floor_only: 가장 넓은 바닥 판 안만 봄. group: 줄기를 따라 소엽을 겹잎으로 묶음 (branches.py).
    drop_edge: 사진 테두리에 닿은 식물·잎(잘려서 온전하지 않음)은 뺌."""
    path = Path(path)
    c = calibrate(path, method, work_side)
    ppc, src = c["ppc"], "chart"
    if not np.isfinite(ppc) and manual_ppc:
        ppc, src = manual_ppc * c["k"], "manual"
    has_scale = np.isfinite(ppc) and ppc > 0
    if not has_scale:
        src = ""
    seg = segment(c["rgb"], c["glare"], c["quad"], ppc, thr, min_area_cm2, min_chroma, hues, stem_cm, floor_only, drop_edge)
    labels, dropped = seg["labels"], list(seg["dropped"])
    ppc_m = ppc if has_scale else max(labels.shape) / NOMINAL_CM
    meas = {}
    for r in measure_frame(labels, ppc_m, c["rgb"], min_area_cm2=0.0, skip=c["glare"]):
        v = int(r["leaf"][1:])
        if r["width_mean"] > 0 and r["length"] / r["width_mean"] > ELONG_MAX:     # 끊고 남은 굵은 줄기 토막
            dropped.append((r["_cnt"], "줄기 토막"))
            labels[labels == v] = 0
        elif np.hypot(r["a"], r["b"]) < PAPER_C and r["texture"] < PAPER_TEX:   # 색 조명 보정 뒤 연두빛이 도는 흰 종이
            dropped.append((r["_cnt"], "종이·라벨 (옅고 매끈함)"))
            labels[labels == v] = 0
        else:
            meas[v] = r
    n = labels.max() + 1
    area_px = np.bincount(labels.ravel(), minlength=n)
    glare_px = np.bincount(labels[c["glare"]], minlength=n)
    comp, apex, base_cm, has_root = {}, set(), {}, False
    if group:                                           # 줄기를 따라 소엽 → 겹잎 (branches.py)
        root = branches.find_root(seg["lab"], seg["fg"], seg["floor"], seg["objects"], ppc_m)
        br = branches.group(labels, seg["fg"], seg["core"], ppc_m, root, {v: area_px[v] / ppc_m ** 2 for v in meas})
        for v in br["node"] | br["loose"]:
            dropped.append((meas.pop(v)["_cnt"], "줄기 마디" if v in br["node"] else "부스러기"))
        comp, apex, base_cm, has_root = br["compound"], br["apex"], br["base_cm"], br["has_root"]
    order = reading_order([(v, (r["cx"], r["cy"]), float(np.ptp(r["_cnt"][:, 1]))) for v, r in meas.items()])
    rank = {v: k for k, v in enumerate(order)}
    if comp and not has_root:                           # 뿌리가 없으면 겹잎 번호도 읽는 순서
        first = {}
        for v in order:
            if v in comp:
                first.setdefault(comp[v], len(first) + 1)
        comp = {v: first[k] for v, k in comp.items()}
    order.sort(key=lambda v: (comp.get(v, 10 ** 6), rank[v]))      # 겹잎끼리 붙여 번호
    size = np.bincount(list(comp.values()), minlength=max(comp.values(), default=0) + 1) if comp else []
    rows = []
    for num, v in enumerate(order, 1):
        r = meas[v]
        gf = glare_px[v] / max(area_px[v], 1)
        k = comp.get(v)
        notes = [m for cond, m in ((r["edge"], "사진 가장자리에 걸림"), (r["frag"] > 0.1, "조각남"),
                                   (gf > GLARE_WARN, "반사 많음 (색 덜 믿을 것)"),
                                   (r["contact"] > CONTACT_WARN, "다른 잎과 맞닿음"),
                                   (r["solidity"] < SOLID_WARN, "잎 여러 장이 붙었을 수 있음"),
                                   (v in apex, "생장점·어린 잎"),
                                   (k is not None and (size[k] == 2 or size[k] > 3 or (size[k] == 1 and has_root)),
                                    f"분지에 잎 {size[k] if k else 0}장"))
                 if cond]
        C, h = float(np.hypot(r["a"], r["b"])), float(np.degrees(np.arctan2(r["b"], r["a"])) % 360)
        row = {"file": path.name, "leaf": num, "compound": k,
               "use": int(not [m for m in notes if not m.startswith("분지에")]), "note": " · ".join(notes),
               "area_cm2": r["area"], "length_cm": r["length"], "width_max_cm": r["width_max"],
               "width_mean_cm": r["width_mean"], "aspect": r["aspect"], "solidity": r["solidity"],
               "convexity": r["convexity"], "waviness": r["waviness"], "crinkle": r["crinkle"], "ruffle": r["ruffle"],
               "bend": r["bend"], "L": r["L"], "a": r["a"], "b": r["b"], "C": C, "h": h, "R": r["R"], "G": r["G"],
               "B": r["B"], "dgci": r["dgci"], "texture": r["texture"], "glare_frac": gf,
               "base_cm": base_cm.get(v, np.nan) if has_scale else np.nan,
               "calibrated": int(bool(c["kind"])), "px_per_cm": ppc / c["k"] if has_scale else np.nan,
               "cx": r["cx"] / c["k"], "cy": r["cy"] / c["k"], "_cnt": r["_cnt"], "_mid": r["_mid"], "_k": k}
        if not has_scale:
            row.update({k_: np.nan for k_ in SIZE_COLS})
        rows.append(row)
    flags = []
    if not c["kind"]:
        flags.append("차트 못 찾음 — 색 보정 안 함" if c["quad"] is None else "차트 칸이 많이 포화됨 — 색 보정 안 함")
    if not has_scale:
        flags.append("크기 기준 없음 — 면적·길이 비움 (px/cm를 넣으세요)")
    areas = [r["area_cm2"] for r in rows]
    info = {"file": path.name, "n_leaves": len(rows), "n_compound": len(set(comp.values())) if group else np.nan,
            "root": int(has_root),
            "total_area_cm2": float(np.nansum(areas)) if has_scale else np.nan,
            "mean_area_cm2": float(np.nanmean(areas)) if has_scale and rows else np.nan,
            "calibrated": int(bool(c["kind"])), "model": c["kind"], "dE00_LOOCV": c["de"],
            "px_per_cm": ppc / c["k"] if has_scale else np.nan, "scale_src": src, "floor_thr": seg["thr"],
            "n_dropped": len(dropped), "flags": " · ".join(flags)}
    return Scan(path, rows, info, _overlay(c, rows, dropped, seg["roi"]), min(1.0, OVERLAY_SIDE / max(c["rgb"].shape[:2])))


def _overlay(c, rows, dropped, roi=None):
    """번호 그림: 본 영역 밖은 어둡게, 잎(소엽)마다 색 윤곽·번호 1, 2, …(확인 필요면 ?)·중심선(가는 흰 선, 길이를 잰 선),
    뺀 줄기 토막·마디와 생장점은 회색, 차트는 흰 사각형."""
    img = to_uint8(c["rgb"]).copy()
    if roi is not None and not roi.all():
        img[~roi] = (img[~roi] * 0.35).astype(np.uint8)
    k = c["k"]                                          # 표의 cx·cy는 원본 크기 기준 → 그림(작업 크기)으로
    lw = max(1, img.shape[1] // 600)
    for cnt, why in dropped:
        cv2.polylines(img, [np.asarray(cnt).astype(np.int32).reshape(-1, 1, 2)], True, (150, 150, 150), lw, cv2.LINE_AA)
    draw = [{**r, "cx": r["cx"] * k, "cy": r["cy"] * k, "leaf": f"{r['leaf']}" + ("" if r["use"] else "?"),
             "occluded": "생장점" in r["note"], "color": leaf_color(str(r["leaf"]))} for r in rows]
    img = draw_leaves(img, draw, mid_lw=max(1, lw // 2))
    if c["quad"] is not None:
        cv2.polylines(img, [np.asarray(c["quad"], np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), lw, cv2.LINE_AA)
    im = Image.fromarray(img)
    im.thumbnail((OVERLAY_SIDE, OVERLAY_SIDE), Image.LANCZOS)
    _legend(im, any(r["base_cm"] == r["base_cm"] for r in rows))      # 뿌리에서 번호를 매겼으면 그 설명도
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


LEGEND = ["1, 2, 3 …  잎(소엽) 번호 = 표(leaves.csv) 한 줄",
          "뿌리에서 줄기를 따라 가까운 분지부터 번호를 매김 · 같은 분지 잎끼리 번호가 이어짐",
          "흰 가는 선: 길이를 잰 중심선 · 회색: 뺀 것(줄기 토막·사진 밖 식물·종이)·생장점 · ?: 확인 필요 (note 열)"]


def _legend(im, from_root):
    """번호 그림 왼쪽 아래에 범례 (한글 글꼴이 없으면 생략). from_root: 뿌리에서부터 번호를 매긴 사진."""
    lines = LEGEND if from_root else [LEGEND[0], LEGEND[2]]
    size = max(12, im.width // 75)
    for name in ("malgun.ttf", "NanumGothic.ttf", "AppleGothic.ttf"):
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            font = None
    if font is None:
        return
    d = ImageDraw.Draw(im, "RGBA")
    pad, lh = size // 2, int(size * 1.4)
    w = max(d.textlength(t, font=font) for t in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad
    y0 = im.height - h - pad
    d.rectangle([pad, y0, pad + w, y0 + h], fill=(0, 0, 0, 170))
    for i, t in enumerate(lines):
        d.text((2 * pad, y0 + pad + i * lh), t, font=font, fill=(255, 255, 255, 255))


def tables(scans):
    """→ (잎 표, 사진 표) DataFrame."""
    leaves = pd.DataFrame([{k: r.get(k) for k in LEAF_COLS} for s in scans for r in s.rows], columns=LEAF_COLS)
    return leaves, pd.DataFrame([s.info for s in scans])


# ---------- 잎 고르기 → 총 면적 · 엑셀 ----------
XLSX_NAME = "leaf_area.xlsx"
XLSX_LEAF = ["file", "leaf", "pick", "compound", "use", "note", "area_cm2", "length_cm", "width_max_cm", "width_mean_cm",
             "aspect", "solidity", "crinkle", "ruffle", "bend", "L", "a", "b", "C", "h", "dgci", "glare_frac", "base_cm",
             "calibrated", "px_per_cm"]
XLSX_SUM = ["file", "n_picked", "picked_area_cm2", "picked_mean_cm2", "not_leaf", "n_leaves", "total_area_cm2",
            "px_per_cm", "calibrated", "flags"]
XLSX_FMT = {"area_cm2": "0.00", "length_cm": "0.00", "width_max_cm": "0.00", "width_mean_cm": "0.00", "aspect": "0.000",
            "solidity": "0.000", "crinkle": "0.000", "ruffle": "0.000", "bend": "0.000", "L": "0.0", "a": "0.0",
            "b": "0.0", "C": "0.0", "h": "0.0", "dgci": "0.000", "glare_frac": "0.00", "base_cm": "0.0",
            "px_per_cm": "0.0", "picked_area_cm2": "0.00", "picked_mean_cm2": "0.00", "total_area_cm2": "0.00"}


def picked(scans, not_leaf=None):
    """잎 표에 pick 열(1 = 잎으로 셈)을 붙이고, 사진마다 고른 잎의 수·총 면적·평균 면적.
    not_leaf: {파일 이름: 잎이 아닌 잎 번호들} (없으면 모두 잎). → (잎 표, 사진 표 XLSX_SUM)"""
    leaves, photos = tables(scans)
    nl = {f: set(v) for f, v in (not_leaf or {}).items()}
    leaves.insert(2, "pick", [int(n not in nl.get(f, ())) for f, n in zip(leaves["file"], leaves["leaf"])])
    g = leaves[leaves["pick"] == 1].groupby("file")["area_cm2"]
    summ = photos.reindex(columns=["file", "n_leaves", "total_area_cm2", "px_per_cm", "calibrated", "flags"])
    summ["n_picked"] = summ["file"].map(g.size()).fillna(0).astype(int)
    scaled = summ["px_per_cm"].notna()
    summ["picked_area_cm2"] = summ["file"].map(g.sum()).fillna(0.0).where(scaled)          # 크기 기준 없으면 빈칸
    summ["picked_mean_cm2"] = (summ["picked_area_cm2"] / summ["n_picked"].where(summ["n_picked"] > 0)).where(scaled)
    summ["not_leaf"] = summ["file"].map(lambda f: ", ".join(map(str, sorted(nl.get(f, ())))))
    return leaves, summ[XLSX_SUM]


def to_xlsx(scans, not_leaf=None):
    """엑셀 파일(bytes): '요약'(사진마다 고른 잎 수·총 면적 — 수식이라 '잎별' 시트의 '잎으로 셈'을 1/0으로 바꾸면 다시
    계산됨) · '잎별'(잎마다 한 줄) · '열 설명'."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as col

    leaves, summ = picked(scans, not_leaf)
    wb = Workbook()
    ws, wl, wh = wb.active, wb.create_sheet("잎별"), wb.create_sheet("열 설명")
    ws.title = "요약"
    head = Font(bold=True)
    fill = PatternFill("solid", fgColor="E8F0E0")

    def header(sheet, cols, widths=None):
        sheet.append([COLUMN_HELP.get(c, (c,))[0] for c in cols])
        for j, c in enumerate(cols, 1):
            cell = sheet.cell(1, j)
            cell.font, cell.fill = head, fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[col(j)].width = (widths or {}).get(c, 11)
        sheet.freeze_panes = "B2"

    def value(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)

    header(wl, XLSX_LEAF, {"file": 18, "note": 28, "leaf": 8, "pick": 9})
    for row in leaves[XLSX_LEAF].itertuples(index=False):
        wl.append([value(v) for v in row])
    n = len(leaves) + 1
    for j, c in enumerate(XLSX_LEAF, 1):
        if c in XLSX_FMT:
            for (cell,) in wl.iter_rows(min_row=2, max_row=n, min_col=j, max_col=j):
                cell.number_format = XLSX_FMT[c]
    wl.auto_filter.ref = f"A1:{col(len(XLSX_LEAF))}{n}"

    rng = {c: f"'잎별'!${col(XLSX_LEAF.index(c) + 1)}$2:${col(XLSX_LEAF.index(c) + 1)}${max(n, 2)}"
           for c in ("file", "pick", "area_cm2")}
    header(ws, XLSX_SUM, {"file": 18, "not_leaf": 16, "flags": 30})
    pos = {c: col(XLSX_SUM.index(c) + 1) for c in XLSX_SUM}
    for i, r in enumerate(summ.itertuples(index=False), 2):
        r = r._asdict()
        f, k, a, p = (f"{pos[c]}{i}" for c in ("file", "n_picked", "picked_area_cm2", "px_per_cm"))
        r["n_picked"] = f'=COUNTIFS({rng["file"]},{f},{rng["pick"]},1)'
        r["picked_area_cm2"] = f'=IF({p}="","",SUMIFS({rng["area_cm2"]},{rng["file"]},{f},{rng["pick"]},1))'
        r["picked_mean_cm2"] = f'=IF(OR({p}="",{k}=0),"",{a}/{k})'
        ws.append([value(r[c]) for c in XLSX_SUM])
        for c in XLSX_SUM:
            if c in XLSX_FMT:
                ws[f"{pos[c]}{i}"].number_format = XLSX_FMT[c]
    ws.row_dimensions[1].height = 32

    wh.append(["'잎별' 시트의 '잎으로 셈'을 1(잎) 또는 0(잎 아님)으로 바꾸면 '요약' 시트의 고른 잎 수·총 면적이 다시 계산됩니다."])
    wh.append([])
    wh.append(["열", "뜻"])
    wh["A3"].font = wh["B3"].font = head
    for c in dict.fromkeys(XLSX_SUM + XLSX_LEAF):
        wh.append(list(COLUMN_HELP.get(c, (c, ""))))
    wh.column_dimensions["A"].width, wh.column_dimensions["B"].width = 22, 90
    wb.calculation.fullCalcOnLoad = True                # 수식 값은 엑셀이 열 때 계산
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def save_xlsx(data, out_dir):
    """엑셀 bytes → out_dir/leaf_area.xlsx (엑셀에서 열려 있으면 '이름_시각' 새 파일). → 저장한 경로"""
    path = Path(out_dir) / XLSX_NAME
    try:
        path.write_bytes(data)
    except PermissionError:
        path = path.with_name(f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}{path.suffix}")
        path.write_bytes(data)
    return path


def mark_not_leaf(scan, nums):
    """번호 그림(JPEG bytes)에서 잎이 아니라고 뺀 번호를 회색으로 덮는다."""
    nums = set(nums)
    if not nums or not scan.draw_scale:
        return scan.overlay
    im = Image.open(io.BytesIO(scan.overlay)).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    lw = max(1, im.width // 600)
    for r in scan.rows:
        if r["leaf"] in nums:
            pts = [tuple(p) for p in np.asarray(r["_cnt"], float).reshape(-1, 2) * scan.draw_scale]
            if len(pts) >= 3:
                d.polygon(pts, fill=(110, 110, 110, 200), outline=(200, 200, 200, 255), width=lw)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def save(scans, out_dir):
    """leaves.csv · leaves_summary.csv · overlays/<이름>_leaves.jpg. 엑셀에서 열려 있으면 새 이름으로 저장."""
    out = Path(out_dir)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    leaves, photos = tables(scans)
    for df, name in ((leaves, "leaves.csv"), (photos, "leaves_summary.csv")):
        with open_writable(out / name) as fh:
            df.to_csv(fh, index=False, float_format="%.4g", lineterminator="\n")
    for s in scans:
        (out / "overlays" / f"{s.path.stem}_leaves.jpg").write_bytes(s.overlay)
    return out


def run(folder, out_dir=None, progress=None, **kw):
    """폴더의 사진(RAW가 있으면 RAW) 전부 → [Scan], 저장 폴더. kw는 scan()의 설정."""
    paths = list_images(folder, prefer_raw=True)
    scans = []
    for i, p in enumerate(paths):
        if progress:
            progress(i / max(len(paths), 1), f"잎 찾는 중 {i + 1}/{len(paths)}: {p.name}")
        scans.append(scan(p, **kw))
    out = save(scans, out_dir or Path(folder) / "_leaves") if scans else None
    if progress:
        progress(1.0, "완료")
    return scans, out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chartcal.leafscan", description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, help="출력 폴더 (기본: 사진 폴더 안 _leaves)")
    ap.add_argument("--method", default="auto", choices=["auto", *PER_FRAME])
    ap.add_argument("--ppc", type=float, default=0.0, help="차트가 없는 사진의 px/cm (원본 사진 기준)")
    ap.add_argument("--thr", type=float, default=0.0, help="바닥과의 색 차이 임계값 (0 = 자동)")
    ap.add_argument("--min-area", type=float, default=MIN_AREA_CM2, help="최소 잎 면적 cm²")
    ap.add_argument("--min-chroma", type=float, default=MIN_CHROMA, help="이보다 무채색인 물체는 잎이 아님")
    ap.add_argument("--side", type=int, default=WORK_SIDE, help="처리 크기(긴 변 px, 0 = 원본)")
    ap.add_argument("--hues", default="green", choices=list(LEAF_HUES), help="잎 색 범위 (any = 색으로 거르지 않음)")
    ap.add_argument("--stem", type=float, default=STEM_CM, help="이보다 가는 줄기·잎자루를 끊음 (cm, 0 = 안 끊음)")
    ap.add_argument("--whole-photo", action="store_true", help="가장 넓은 바닥 판 밖도 봄")
    ap.add_argument("--keep-edge", action="store_true", help="사진 테두리에 닿은 식물·잎도 셈 (기본: 뺌)")
    a = ap.parse_args(argv)
    scans, out = run(a.folder, a.out, lambda p, m: print(f"[{p * 100:5.1f}%] {m}", flush=True), method=a.method,
                     manual_ppc=a.ppc, thr=a.thr or None, min_area_cm2=a.min_area, min_chroma=a.min_chroma,
                     work_side=a.side, hues=a.hues, stem_cm=a.stem, floor_only=not a.whole_photo,
                     drop_edge=not a.keep_edge)
    for s in scans:
        print(f" {s.name}: 잎 {s.info['n_leaves']}개" + (f" · {s.info['flags']}" if s.info["flags"] else ""))
    print(f" 저장 위치: {out}")


if __name__ == "__main__":
    main()
