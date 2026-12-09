"""Các thuật toán và thao tác ảnh dùng chung cho ứng dụng demo."""

from __future__ import annotations

import time

import cv2
import numpy as np


NUMPY_ALGORITHM = "NumPy tự cài đặt"
MAX_ITER = 40
EPSILON = 1e-4
N_INIT = 3


def color_features(image_bgr: np.ndarray, color_space: str, use_xy: bool, spatial_weight: float) -> np.ndarray:
    """Tạo vector đặc trưng màu chuẩn hóa [0, 1], tùy chọn thêm tọa độ x/y."""
    if color_space == "RGB":
        color = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    elif color_space == "HSV":
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue = hsv[:, :, 0] * (2 * np.pi / 180.0)
        saturation = hsv[:, :, 1] / 255.0
        # Hue là góc: hai màu đỏ ở hai đầu miền Hue phải gần nhau.
        color = np.stack(((saturation * np.cos(hue) + 1) / 2,
                          (saturation * np.sin(hue) + 1) / 2,
                          hsv[:, :, 2] / 255.0), axis=2)
    elif color_space == "CIELAB":
        color = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    else:
        raise ValueError(f"Không gian màu không hỗ trợ: {color_space}")

    feature_map = color
    if use_xy:
        height, width = image_bgr.shape[:2]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xy = np.stack((xx / max(width - 1, 1), yy / max(height - 1, 1)), axis=2)
        feature_map = np.concatenate((color, xy * spatial_weight), axis=2)
    return feature_map.reshape(-1, feature_map.shape[2]).astype(np.float32)


def _kmeans_numpy(features: np.ndarray, k: int, seed: int, max_iter: int = MAX_ITER,
                  n_init: int = N_INIT) -> tuple[np.ndarray, int, float]:
    """Chạy nhiều khởi tạo, giữ nghiệm có tổng bình phương sai số nhỏ nhất."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        candidate = _kmeans_once(features, k, rng, max_iter)
        if best is None or candidate[2] < best[2]:
            best = candidate
    return best


def _kmeans_once(features: np.ndarray, k: int, rng: np.random.Generator,
                 max_iter: int) -> tuple[np.ndarray, int, float]:
    """K-Means++ tự cài đặt: khởi tạo, gán nhãn Euclidean và cập nhật tâm."""
    n_samples = features.shape[0]
    centers = np.empty((k, features.shape[1]), dtype=np.float32)
    centers[0] = features[rng.integers(n_samples)]
    min_dist_sq = np.sum((features - centers[0]) ** 2, axis=1)
    for index in range(1, k):
        probabilities = min_dist_sq.astype(np.float64)
        total = float(probabilities.sum())
        chosen = rng.integers(n_samples) if total <= 1e-12 else rng.choice(n_samples, p=probabilities / total)
        centers[index] = features[chosen]
        min_dist_sq = np.minimum(min_dist_sq, np.sum((features - centers[index]) ** 2, axis=1))

    labels = np.full(n_samples, -1, dtype=np.int32)
    squared_norms = np.sum(features * features, axis=1, keepdims=True)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        distances = (
            squared_norms
            + np.sum(centers * centers, axis=1)[None, :]
            - 2.0 * features @ centers.T
        )
        new_labels = np.argmin(distances, axis=1).astype(np.int32)
        new_centers = centers.copy()
        counts = np.bincount(new_labels, minlength=k)
        sums = np.stack([np.bincount(new_labels, weights=features[:, dim], minlength=k)
                         for dim in range(features.shape[1])], axis=1)
        for cluster_id in range(k):
            if counts[cluster_id]:
                new_centers[cluster_id] = sums[cluster_id] / counts[cluster_id]
            else:
                new_centers[cluster_id] = features[rng.integers(n_samples)]
        shift = float(np.sqrt(np.sum((new_centers - centers) ** 2)))
        unchanged = np.array_equal(new_labels, labels)
        labels, centers = new_labels, new_centers
        if unchanged or shift < EPSILON:
            break

    # Khi chạm giới hạn lặp, vẫn gán nhãn theo các tâm cuối cùng.
    distances = squared_norms + np.sum(centers * centers, axis=1)[None, :] - 2.0 * features @ centers.T
    labels = np.argmin(distances, axis=1).astype(np.int32)
    final_distances = np.sum((features - centers[labels]) ** 2, axis=1)
    return labels, iterations, float(final_distances.sum())


def run_kmeans(
    image_bgr: np.ndarray,
    k: int,
    color_space: str = "CIELAB",
    use_xy: bool = False,
    spatial_weight: float = 0.25,
    algorithm: str = "NumPy tự cài đặt",
    seed: int = 42,
) -> dict:
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3 or image_bgr.size == 0 or image_bgr.dtype != np.uint8):
        raise ValueError("Ảnh phải có 3 kênh BGR, kiểu uint8 và không rỗng.")
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= image_bgr.shape[0] * image_bgr.shape[1]:
        raise ValueError("K phải từ 2 đến số pixel của ảnh xử lý.")
    if not np.isfinite(spatial_weight) or spatial_weight < 0:
        raise ValueError("Trọng số không gian phải hữu hạn và không âm.")
    if algorithm not in (NUMPY_ALGORITHM, "OpenCV"):
        raise ValueError(f"Cài đặt K-Means không hỗ trợ: {algorithm}")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("Random seed phải từ 0 đến 2147483647.")
    features = color_features(image_bgr, color_space, use_xy, spatial_weight)
    started = time.perf_counter()
    if algorithm == NUMPY_ALGORITHM:
        labels, iterations, compactness = _kmeans_numpy(features, k, seed)
        iteration_text = str(iterations)
    else:
        cv2.setRNGSeed(seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, MAX_ITER, EPSILON)
        compactness, labels, _ = cv2.kmeans(features, k, None, criteria, N_INIT, cv2.KMEANS_PP_CENTERS)
        iteration_text = f"tối đa {MAX_ITER} / lần khởi tạo"
        compactness = float(compactness)
    elapsed_ms = (time.perf_counter() - started) * 1000
    height, width = image_bgr.shape[:2]
    return {
        "labels": labels.reshape(height, width),
        "compactness": float(compactness),
        "elapsed_ms": elapsed_ms,
        "iterations": iteration_text,
        "algorithm": algorithm,
        "k": k,
        "attempts": N_INIT,
    }


def palette_labels(labels: np.ndarray, k: int) -> np.ndarray:
    palette = np.array(
        [[235, 92, 74], [48, 181, 116], [74, 134, 232], [240, 189, 57], [173, 88, 210],
         [44, 190, 206], [242, 133, 60], [135, 145, 158], [119, 91, 205], [190, 160, 118]],
        dtype=np.uint8,
    )
    return palette[np.asarray(labels) % min(k, len(palette))]


def clean_mask(
    mask: np.ndarray,
    median_on: bool = True,
    median_size: int = 5,
    opening_on: bool = True,
    closing_on: bool = True,
    morphology_size: int = 5,
    largest_component: bool = False,
    min_area_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về mặt nạ sau median, sau morphology, và sau lọc thành phần."""
    median = cv2.medianBlur(mask, median_size) if median_on and median_size > 1 else mask.copy()
    morphology = median.copy()
    if morphology_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology_size, morphology_size))
        if opening_on:
            morphology = cv2.morphologyEx(morphology, cv2.MORPH_OPEN, kernel)
        if closing_on:
            morphology = cv2.morphologyEx(morphology, cv2.MORPH_CLOSE, kernel)
    components = morphology.copy()
    count, component_map, stats, _ = cv2.connectedComponentsWithStats(components, 8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        threshold = min_area_fraction * mask.size
        valid_ids = np.where(areas >= threshold)[0] + 1
        if largest_component and len(valid_ids):
            valid_ids = np.array([valid_ids[np.argmax(stats[valid_ids, cv2.CC_STAT_AREA])]])
        components = np.isin(component_map, valid_ids).astype(np.uint8) * 255
    return median, morphology, components


def score_mask(predicted: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    if predicted.ndim != 2 or predicted.shape != ground_truth.shape:
        raise ValueError("Mặt nạ dự đoán và Ground Truth phải có cùng kích thước 2D.")
    pred = predicted > 0
    truth = ground_truth > 0
    intersection = int(np.logical_and(pred, truth).sum())
    union = int(np.logical_or(pred, truth).sum())
    denom = int(pred.sum() + truth.sum())
    iou = intersection / union if union else 1.0
    dice = (2 * intersection / denom) if denom else 1.0
    return iou, dice


def color_composite(image_bgr: np.ndarray, mask: np.ndarray, background_bgr: tuple[int, int, int]) -> np.ndarray:
    background = np.full_like(image_bgr, background_bgr, dtype=np.uint8)
    return np.where((mask > 0)[:, :, None], image_bgr, background)


def choose_clusters(labels: np.ndarray, fg_points: list[tuple[int, int]],
                    bg_points: list[tuple[int, int]]) -> tuple[set[int], set[int], np.ndarray]:
    h, w = labels.shape
    fg_ids = {int(labels[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]) for x, y in fg_points}
    bg_ids = {int(labels[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]) for x, y in bg_points}
    mask = np.isin(labels, list(fg_ids - bg_ids)).astype(np.uint8) * 255
    return fg_ids, bg_ids, mask
