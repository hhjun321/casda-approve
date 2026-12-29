"""SOP 1단계 4번: 검은 영역(강판 아님) mask."""
import cv2
import numpy as np

DARK_THR = 20


def dark_mask(gray):
    """True = 검은 영역."""
    d = (cv2.blur(gray, (15, 15)) < DARK_THR).astype(np.uint8)
    return cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)).astype(bool)
