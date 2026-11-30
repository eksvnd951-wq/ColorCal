import numpy as np

from chartcal import reference as ref
from chartcal.color import delta_e_2000, linear_srgb_to_lab_d50, linear_to_srgb

# Sharma, Wu & Dalal (2005) CIEDE2000 시험 데이터 일부
SHARMA = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
          ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
          ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
          ((50, 0, 0), (50, -1, 2), 2.3669),
          ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082)]


def test_ciede2000_sharma():
    for a, b, expected in SHARMA:
        assert abs(float(delta_e_2000(np.array(a), np.array(b))) - expected) < 1e-4


def test_reference_lab_reproduces_table_srgb():
    """표의 L*a*b*(D50)를 Bradford로 D65 sRGB로 바꾸면 제조사 표의 sRGB와 1/255 이내로 같아야 한다."""
    diff = np.abs(linear_to_srgb(ref.REF_LIN) - ref.REF_SRGB_TABLE) * 255
    assert diff.max() <= 1.01


def test_lab_roundtrip():
    assert np.abs(linear_srgb_to_lab_d50(ref.REF_LIN) - ref.REF_LAB).max() < 1e-9
