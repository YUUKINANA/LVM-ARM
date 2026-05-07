"""
OpenCV 筹码检测模块
使用颜色分割 + 霍夫圆检测精确定位筹码
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional


# 筹码颜色范围（HSV）— 需要根据实际场景微调
CHIP_COLORS_HSV = {
    "20筹码": {
        "lower": (40, 80, 80),   # 绿色
        "upper": (80, 255, 255),
    },
    "10筹码": {
        "lower": (100, 80, 80),  # 蓝色
        "upper": (130, 255, 255),
    },
    "青色筹码": {
        "lower": (80, 60, 80),   # 青色
        "upper": (100, 255, 255),
    },
    "黄色筹码": {
        "lower": (20, 80, 80),   # 黄色
        "upper": (35, 255, 255),
    },
    "100筹码": {
        "lower": (5, 100, 100),  # 橙色
        "upper": (18, 255, 255),
    },
    "1筹码": {
        "lower": (0, 0, 180),    # 白色/灰色
        "upper": (180, 30, 255),
    },
    "50筹码": {
        "lower": (40, 80, 80),   # 绿色（另一种绿色）
        "upper": (85, 255, 255),
    },
}


def detect_chips_hsv(frame: np.ndarray) -> List[Dict]:
    """
    使用颜色分割检测筹码
    返回: [{"name": "20筹码", "box": (x1,y1,x2,y2), "center": (cx,cy), "radius": r}, ...]
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = frame.shape[:2]
    results = []

    for name, color_range in CHIP_COLORS_HSV.items():
        lower = np.array(color_range["lower"])
        upper = np.array(color_range["upper"])

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)

        # 霍夫圆检测
        circles = cv2.HoughCircles(
            mask, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
            param1=100, param2=25, minRadius=15, maxRadius=80
        )

        if circles is not None:
            circles = np.round(circles[0]).astype("int")
            for (cx, cy, r) in circles:
                x1, y1 = max(0, cx - r), max(0, cy - r)
                x2, y2 = min(w, cx + r), min(h, cy + r)
                results.append({
                    "name": name,
                    "box": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "radius": r
                })

    # 合并重叠检测
    results = _merge_overlapping(results)
    return results


def detect_chips_contour(frame: np.ndarray) -> List[Dict]:
    """
    使用轮廓检测 + 最小外接圆 检测筹码（备选方案）
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
        param1=100, param2=20, minRadius=15, maxRadius=80
    )

    h, w = frame.shape[:2]
    results = []
    if circles is not None:
        circles = np.round(circles[0]).astype("int")
        for (cx, cy, r) in circles:
            x1, y1 = max(0, cx - r), max(0, cy - r)
            x2, y2 = min(w, cx + r), min(h, cy + r)
            results.append({
                "name": "筹码",
                "box": (x1, y1, x2, y2),
                "center": (cx, cy),
                "radius": r
            })
    return results


def _merge_overlapping(detections: List[Dict], overlap_thresh: float = 0.5) -> List[Dict]:
    """
    合并重叠的检测框
    """
    if not detections:
        return []
    boxes = [(d["box"][0], d["box"][1], d["box"][2], d["box"][3]) for d in detections]
    indices = cv2.dnn.NMSBoxes(boxes, [1.0] * len(boxes), 0.5, overlap_thresh)
    if len(indices) > 0:
        indices = indices.flatten()
        return [detections[i] for i in indices]
    return []


def recognize_chip_value(roi: np.ndarray) -> str:
    """
    识别筹码上的数字（简易OCR）
    待完善：可以使用 pytesseract 或模板匹配
    """
    # TODO: 实现数字识别
    return ""


def get_color_at_center(frame: np.ndarray, cx: int, cy: int) -> Tuple[int, int, int]:
    """获取中心点的 BGR 颜色"""
    h, w = frame.shape[:2]
    if 0 <= cx < w and 0 <= cy < h:
        return tuple(frame[cy, cx])
    return (0, 0, 0)
