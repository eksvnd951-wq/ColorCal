"""형질 이름과 정의 — 그림·보고서·앱이 같은 용어를 쓰도록 한 곳에 둔다 (무거운 import 없음).

TRAITS: 열 이름 → Term(그래프 제목, 형질 이름, 기호, 단위, 정의, 출처, 영문 용어).
정의는 논문 표처럼 한 줄 안팎으로 짧게. 출처는 저자·연도만 (전체 서지는 REFS).
단위의 $...$ 는 matplotlib 수식 (위첨자 빼기 기호가 맑은 고딕에 없어서).
"""
from collections import namedtuple

Term = namedtuple("Term", "title name symbol unit definition ref english")

TRAITS = {
    "area_cm2": Term("식물체 투영면적 (PSA, cm²)", "식물체 투영면적", "PSA", "cm²",
                     "위에서 본 식물 면적. 겹치거나 기울어진 잎은 작게 잡힘", "", "Projected shoot area"),
    "area_rel": Term("상대 투영면적 (DAT 0 = 100%)", "상대 투영면적", "", "%",
                     "처리 개시일(DAT 0)의 투영면적 = 100", "", "Relative PSA"),
    "rgr": Term("상대생장률 (RGR, $\\mathregular{d^{-1}}$)", "상대생장률", "RGR", "$\\mathregular{d^{-1}}$",
                "하루당 ln(투영면적) 증가량", "Hoffmann & Poorter 2002", "Relative growth rate"),
    "L": Term("명도 (L*)", "명도", "L*", "", "밝기. 0 검정 – 100 흰색", "CIE 1976", "Lightness"),
    "a": Term("적색도 (a*)", "적색도", "a*", "", "빨강(+)–초록(-) 축. 음수가 클수록 초록", "CIE 1976", "Redness–greenness"),
    "b": Term("황색도 (b*)", "황색도", "b*", "", "노랑(+)–파랑(-) 축. 클수록 노랑", "CIE 1976", "Yellowness–blueness"),
    "C": Term("채도 (C*)", "채도", "C*", "", "√(a*² + b*²). 색의 선명한 정도", "McGuire 1992", "Chroma"),
    "h": Term("색상각 (h°)", "색상각", "h°", "°", "atan2(b*, a*). 90° 노랑 – 180° 초록", "McGuire 1992", "Hue angle"),
    "dgci": Term("암녹색지수 (DGCI)", "암녹색지수", "DGCI", "", "색상·채도·밝기(HSB)로 계산한 짙은 녹색 정도, 0–1",
                 "Karcher & Richardson 2003", "Dark green color index"),
    "solidity": Term("Solidity", "Solidity", "", "", "투영면적 ÷ 볼록껍질 면적. 잎이 좁아지거나 말리면 감소", "", "Solidity"),
    "fractal_dim": Term("윤곽 복잡도 (D)", "윤곽 복잡도", "D", "",
                        "가장자리가 꼬불꼬불한 정도. 매끈하면 1, 복잡할수록 큼 (박스 계수법)", "Bruno et al. 2008", "Fractal dimension"),
    "tip_width": Term("잎끝 폭 (cm)", "잎끝 폭", "", "cm", "바깥 성엽 잎끝에서 0.5 cm 안쪽까지의 평균 폭", "", "Leaf-tip width"),
    "tip_reach": Term("잎끝 돌출 길이 (cm)", "잎끝 돌출 길이", "", "cm", "잎끝이 양옆 잎 사이 오목한 곳보다 튀어나온 길이", "", "Leaf-tip protrusion"),
    "n_tips": Term("측정 잎끝 수", "측정 잎끝 수", "", "", "옆 식물·사진 가장자리에 닿지 않아 잰 잎끝 개수", "", "Number of leaf tips"),
    "hue": Term("선형 RGB 색상 (°)", "선형 RGB 색상", "", "°", "식물 분할에 쓰는 색상 (60 노랑 · 120 초록). 그림에는 h° 사용", "", "Linear RGB hue"),
}
DAT = Term("처리 후 일수 (DAT)", "처리 후 일수", "DAT", "d", "처리 개시일 = 0", "", "Days after treatment")

REFS = {
    "CIE 1976": "CIE (2004) Colorimetry, 3rd ed. CIE 15:2004.",
    "McGuire 1992": "McGuire RG (1992) Reporting of objective color measurements. HortScience 27:1254–1255.",
    "Karcher & Richardson 2003": "Karcher DE, Richardson MD (2003) Quantifying turfgrass color using digital image "
                                 "analysis. Crop Sci 43:943–951.",
    "Bruno et al. 2008": "Bruno OM, de Oliveira Plotze R, Falvo M, de Castro M (2008) Fractal dimension applied to "
                         "plant identification. Inf Sci 178:2722–2733.",
    "Hoffmann & Poorter 2002": "Hoffmann WA, Poorter H (2002) Avoiding bias in calculations of relative growth rate. "
                               "Ann Bot 90:37–42.",
}


def title(key):
    return TRAITS[key].title if key in TRAITS else key


def glossary(keys, extra=(DAT,)):
    """용어 표의 행 [Term] — 형질 이름 · 기호 · 단위 · 정의 · 출처."""
    return [TRAITS[k] for k in keys if k in TRAITS] + list(extra)


def plain_unit(u):
    """matplotlib 수식 단위를 글자로 (HTML·앱 표용)."""
    return u.replace("$\\mathregular{d^{-1}}$", "d⁻¹")
