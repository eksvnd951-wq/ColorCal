"""잎 끝 찾기(tips.py)를 가상 로제트로 검증: 잎 수만큼 끝을 찾고, 좁은 잎은 끝 폭이 작고, 옆 식물과 닿은 끝은 뺌."""
import cv2
import numpy as np

from chartcal.plant import _other_near
from chartcal.tips import leaf_tips, peaks_valleys, tip_summary

PPC = 15.0


def rosette(widths_cm, length_cm=4.0, size=400, c=(200, 200)):
    m = np.zeros((size, size), np.uint8)
    for i, w in enumerate(widths_cm):
        a = 2 * np.pi * i / len(widths_cm)
        L = length_cm * PPC
        e = (int(c[0] + np.cos(a) * L / 2), int(c[1] + np.sin(a) * L / 2))
        cv2.ellipse(m, e, (int(L / 2), int(w * PPC / 2)), np.degrees(a), 0, 360, 1, -1)
    return m.astype(bool)


def test_peaks_valleys_ignores_small_bumps():
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    s = 10 * np.cos(3 * t) + 0.5 * np.sin(40 * t)          # 큰 봉우리 3개 + 작은 톱니
    pv = peaks_valleys(s, 5)
    assert len(pv) == 3
    assert all(s[p] > 8 and s[v] < -8 for p, v in pv)


def test_one_tip_per_leaf_and_narrow_leaves_have_narrow_tips():
    wide = tip_summary(leaf_tips(rosette([2.0] * 6), PPC))
    narrow = tip_summary(leaf_tips(rosette([0.8] * 6), PPC))
    assert wide["n_tips"] == 6 and narrow["n_tips"] == 6
    assert narrow["tip_width"] < 0.7 * wide["tip_width"]
    assert 1.0 < wide["tip_reach"] < narrow["tip_reach"] < 4.0   # 잎 길이 4 cm; 넓은 잎일수록 가운데서 겹쳐 덜 튀어나옴


def test_tip_touching_a_neighbour_is_not_counted():
    m = rosette([1.5] * 4)                                   # 오른쪽 잎 끝 ≈ (260, 200)
    lab = m.astype(np.int32)
    lab[190:211, 262:280] = 2                                # 옆 식물이 오른쪽 잎 끝에 붙음
    tips = leaf_tips(lab == 1, PPC, 1, _other_near(lab))
    assert len(tips) == 4
    assert sum(t["free"] for t in tips) == 3
    assert tip_summary(tips)["n_tips"] == 3
