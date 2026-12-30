import numpy as np
import pandas as pd
import pytest

from casda import crops

DARK0 = np.zeros((256, 1600), bool)


def covers(g, x, y, w, h):
    """허용 범위 양 끝의 창이 이미지 안에 있고 여백 상자(이미지로 자른 것)를 덮는다."""
    bx0, bx1 = max(0, x - 16), min(1600, x + w + 16)
    by0, by1 = max(0, y - 16), min(256, y + h + 16)
    for wx in (g["x_min"], g["x_max"]):
        assert 0 <= wx <= 1600 - g["win_w"] and wx <= bx0 and wx + g["win_w"] >= bx1
    for wy in (g["y_min"], g["y_max"]):
        assert 0 <= wy <= 256 - g["win_h"] and wy <= by0 and wy + g["win_h"] >= by1


@pytest.mark.parametrize("cap", [3, 4, 6])
def test_window_covers_box_all_shapes(cap):
    for w in range(1, 225, 7):
        for h in range(1, 257, 5):
            for x, y in ((0, 0), (700, (256 - h) // 2), (1600 - w, 256 - h)):
                g = crops.geometry(x, y, w, h, cap)
                assert not g["wide"] and 2 <= g["z"] <= cap
                assert g["x_min"] <= g["x_max"] and g["y_min"] <= g["y_max"]
                covers(g, x, y, w, h)


def test_bucket_is_smallest_covering_not_nearest_ratio():
    g = crops.geometry(700, 100, 200, 40, 4)  # 상자 232x72: 비율 3.2는 512x128에 가깝지만 덮지 못한다
    assert g["bucket"] == 5 and g["win_h"] >= 72
    assert crops.geometry(700, 100, 40, 200, 4)["bucket"] == 2
    assert crops.geometry(700, 100, 50, 50, 4)["bucket"] == 0


def test_zoom_cap():
    for cap in (3, 4, 6):
        assert crops.geometry(700, 100, 10, 10, cap)["z"] == cap


def test_wide_boundary():
    g = crops.geometry(700, 100, 224, 20, 4)  # L = 256
    assert not g["wide"] and g["z"] == 2
    g = crops.geometry(700, 100, 225, 20, 4)  # L = 257
    assert g["wide"] and (g["z"], g["bucket"], g["win_w"], g["win_h"]) == (2, 0, 256, 256)
    assert (g["x_min"], g["x_max"], g["y_min"], g["y_max"]) == (-1, -1, -1, -1)


def test_tall_defect_is_regular():
    g = crops.geometry(700, 0, 10, 256, 6)
    assert not g["wide"] and (g["z"], g["win_h"], g["y_min"], g["y_max"]) == (2, 256, 0, 0)
    assert g["bucket"] == 1


def test_edge_range_is_clipped():
    g = crops.geometry(0, 0, 10, 10, 4)
    assert (g["x_min"], g["x_max"], g["y_min"], g["y_max"]) == (0, 0, 0, 0)


def test_wide_candidates_boundary_condition():
    x0, dark, ok = crops.wide_candidates(100, 400, [(250, 50)], DARK0)
    assert ok and x0.tolist() == [64, 128, 192, 320] and not dark.any()


def test_wide_candidates_fallback_and_none():
    x0, _, ok = crops.wide_candidates(100, 400, [(0, 1600)], DARK0)  # 어느 창에도 다 안 들어옴
    assert not ok and x0.tolist() == [0, 64, 128, 192, 256, 320]
    dark = DARK0.copy()
    dark[:, :100] = True  # x0=0 창은 39%, x0=64 창은 14%
    x0, frac, ok = crops.wide_candidates(100, 400, [], dark)
    assert ok and x0.tolist() == [128, 192, 256, 320]
    x0, frac, ok = crops.wide_candidates(100, 400, [], ~DARK0)
    assert not ok and len(x0) == len(frac) == 0


def test_overlap_chain_and_threshold():
    def win(x):
        return np.array([[x, 0, 100, 100]])

    assert crops.overlap_sizes([win(0), win(30), win(60), win(300)]).tolist() == [3, 3, 3, 1]
    assert crops.overlap_sizes([win(0), win(45)]).tolist() == [1, 1]  # IoU 0.38
    many = np.array([[900, 0, 100, 100], [30, 0, 100, 100]])  # 후보 중 한 쌍만 겹쳐도 잇는다
    assert crops.overlap_sizes([win(0), many]).tolist() == [2, 2]
    assert crops.overlap_sizes([win(0), np.zeros((0, 4), int)]).tolist() == [1, 1]


def defects(*rows):
    return pd.DataFrame([dict(defect_id=f"d{i}", class_id=c, x=x, y=y, w=w, h=h, tail=t)
                         for i, (c, x, y, w, h, t) in enumerate(rows)])


def test_crops_for_image():
    g = defects((3, 700, 100, 20, 20, "none"), (3, 710, 100, 20, 20, "none"), (1, 705, 100, 20, 20, "none"),
                (3, 705, 100, 5, 5, "low"), (3, 100, 100, 400, 20, "none"), (4, 250, 100, 50, 20, "low"))
    wide = crops.wide_for_image(g, DARK0)
    assert list(wide) == ["d4"] and wide["d4"][0].tolist() == [64, 128, 192, 320]  # low 결함도 경계 조건 대상
    rows = crops.crops_for_image(g, DARK0, 4, wide)
    assert [r["defect_id"] for r in rows] == ["d0", "d1", "d2", "d4"]  # low는 중심이 아니다
    assert [r["overlap_k"] for r in rows] == [2, 2, 1, 1]  # class가 다르면 잇지 않는다
    assert all(r["keep"] for r in rows) and rows[3]["wide"] and rows[3]["dark_center"] == 0


def test_dark_center_drops_crop():
    dark = DARK0.copy()
    dark[:, :800] = True
    g = defects((3, 700, 100, 20, 20, "none"), (3, 1200, 100, 20, 20, "none"), (3, 100, 100, 400, 20, "none"))
    rows = crops.crops_for_image(g, dark, 4, crops.wide_for_image(g, dark))
    assert [r["keep"] for r in rows] == [False, True, False]
    assert rows[0]["dark_center"] > 0.1 and rows[1]["dark_center"] == 0 and rows[2]["dark_center"] > 0.1
