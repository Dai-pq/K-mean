"""Đọc ảnh, quy đổi tọa độ và xuất ảnh ở độ phân giải gốc."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def read_image_bytes(data: bytes, grayscale: bool = False) -> np.ndarray:
    try:
        with Image.open(BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            return np.array(image.convert("L" if grayscale else "RGB"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn tệp JPG/PNG hợp lệ.") from exc


def resize_for_processing(image: np.ndarray, max_edge: int = 560) -> np.ndarray:
    h, w = image.shape[:2]
    if h < 1 or w < 1 or max_edge < 1:
        raise ValueError("Kích thước ảnh và cạnh xử lý phải lớn hơn 0.")
    scale = min(1.0, max_edge / max(h, w))
    if scale == 1:
        return image.copy()
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def map_click(event: dict, shape: tuple[int, int]) -> tuple[int, int]:
    """Tọa độ CSS do component trả về được đổi về pixel ảnh xử lý."""
    h, w = shape
    display_w = float(event.get("width") or w)
    display_h = float(event.get("height") or h)
    values = (display_w, display_h, float(event["x"]), float(event["y"]))
    if not all(np.isfinite(value) for value in values) or display_w <= 0 or display_h <= 0:
        raise ValueError("Tọa độ hoặc kích thước hiển thị không hợp lệ.")
    x = int(float(event["x"]) * w / display_w)
    y = int(float(event["y"]) * h / display_h)
    return min(max(x, 0), w - 1), min(max(y, 0), h - 1)


def fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if mask.shape != shape else mask


def build_exports(image_bgr: np.ndarray, mask: np.ndarray,
                  background: tuple[int, int, int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chỉ phóng mask; giữ nguyên pixel đối tượng từ ảnh gốc."""
    h, w = image_bgr.shape[:2]
    output_mask = fit_mask(mask, (h, w))
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.dstack((original_rgb, output_mask))
    if isinstance(background, np.ndarray):
        bg = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = np.full_like(image_bgr, background)
    composite = np.where((output_mask > 0)[:, :, None], image_bgr, bg)
    return output_mask, rgba, cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)


def as_png_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()
