"""Bốn ảnh demo tổng hợp có ground truth nhị phân đi kèm."""

from __future__ import annotations

import cv2
import numpy as np


SIZE = (480, 320)


def _background(kind: str) -> np.ndarray:
    width, height = SIZE
    yy, xx = np.mgrid[0:height, 0:width]
    if kind == "plain":
        base = np.zeros((height, width, 3), dtype=np.float32)
        base[:] = (222, 226, 232)
        base += (xx / width * 7 - 3)[:, :, None]
    elif kind == "shadow":
        v = 232 - (yy / height * 17)
        base = np.stack((v, v, v), axis=2).astype(np.float32)
    elif kind == "similar":
        base = np.zeros((height, width, 3), dtype=np.float32)
        base[:] = (120, 156, 184)
        base += (xx / width * 5 - 2)[:, :, None]
    else:
        base = np.zeros((height, width, 3), dtype=np.float32)
        base[:] = (170, 125, 78)
        base += (yy / height * 9 - 4)[:, :, None]
    return np.clip(base, 0, 255).astype(np.uint8)


def make_sample(name: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Trả ảnh BGR, ground truth 0/255 và điểm seed mặc định của vật thể."""
    image = _background(name)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    if name == "plain":
        cv2.ellipse(image, (240, 170), (95, 120), -8, 0, 360, (54, 74, 221), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (240, 170), (95, 120), -8, 0, 360, 255, -1, cv2.LINE_AA)
        seed = (240, 170)
    elif name == "shadow":
        cv2.ellipse(image, (255, 244), (135, 32), 0, 0, 360, (170, 174, 180), -1, cv2.LINE_AA)
        cv2.ellipse(image, (240, 168), (85, 112), 0, 0, 360, (195, 90, 43), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (240, 168), (85, 112), 0, 0, 360, 255, -1, cv2.LINE_AA)
        seed = (240, 160)
    elif name == "similar":
        # Vật thể có màu gần với nền; đường viền sáng nhẹ tạo khác biệt tinh tế.
        cv2.ellipse(image, (240, 170), (104, 126), 0, 0, 360, (104, 139, 164), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (240, 170), (104, 126), 0, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(image, (240, 170), (104, 126), 0, 0, 360, (110, 145, 170), 4, cv2.LINE_AA)
        seed = (240, 170)
    elif name == "multiple":
        cv2.circle(image, (145, 155), 62, (49, 79, 226), -1, cv2.LINE_AA)
        cv2.circle(mask, (145, 155), 62, 255, -1, cv2.LINE_AA)
        cv2.rectangle(image, (270, 90), (385, 225), (60, 190, 85), -1, cv2.LINE_AA)
        cv2.rectangle(mask, (270, 90), (385, 225), 255, -1, cv2.LINE_AA)
        seed = (145, 155)
    else:
        raise ValueError(f"Mẫu không hợp lệ: {name}")
    return image, mask, seed


SAMPLE_OPTIONS = {
    "Nền đơn sắc · vật thể tương phản": "plain",
    "Bóng đổ · nền sáng": "shadow",
    "Màu vật thể gần màu nền": "similar",
    "Nhiều vật thể rời rạc": "multiple",
}
