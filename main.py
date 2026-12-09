"""Tách nền bằng K-Means trên màu Lab hoặc màu Lab kết hợp tọa độ pixel."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from image_utils import read_image_bytes
from kmeans_core import clean_mask as core_clean_mask, color_features, run_kmeans

PALETTE = np.array(
    [
        [230, 70, 70], [60, 190, 80], [70, 120, 230], [230, 190, 50],
        [190, 70, 210], [50, 200, 210], [230, 130, 50], [140, 140, 140],
        [100, 60, 180], [80, 150, 150],
    ],
    dtype=np.uint8,
)


def read_image(path: Path) -> np.ndarray:
    """Đọc ảnh kể cả khi đường dẫn có dấu tiếng Việt trên Windows."""
    return cv2.cvtColor(read_image_bytes(path.read_bytes()), cv2.COLOR_RGB2BGR)


def write_image(path: Path, image: np.ndarray) -> None:
    """Ghi ảnh kể cả khi đường dẫn có dấu tiếng Việt trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"Không ghi được ảnh: {path}")
    encoded.tofile(str(path))


def make_features(image: np.ndarray, mode: str, spatial_weight: float) -> np.ndarray:
    """Tạo vector đặc trưng cho từng pixel; các chiều được chuẩn hóa về [0, 1]."""
    return color_features(image, "CIELAB", mode == "color_xy", spatial_weight)


def cluster_image(image: np.ndarray, k: int, mode: str, spatial_weight: float, seed: int) -> tuple[np.ndarray, float]:
    result = run_kmeans(image, k, use_xy=mode == "color_xy", spatial_weight=spatial_weight,
                        algorithm="OpenCV", seed=seed)
    return result["labels"], result["compactness"]


def label_visualization(labels: np.ndarray, k: int) -> np.ndarray:
    colors = np.array([PALETTE[i % len(PALETTE)] for i in range(k)], dtype=np.uint8)
    result = colors[labels]
    for cluster_id in range(k):
        yy, xx = np.where(labels == cluster_id)
        if len(xx):
            point = (int(np.median(xx)), int(np.median(yy)))
            cv2.putText(result, str(cluster_id), point, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return result


def cluster_masks(labels: np.ndarray, k: int) -> np.ndarray:
    """Tạo ảnh lưới gồm mặt nạ trắng/đen của từng cụm."""
    height, width = labels.shape
    thumb_w = min(360, width)
    thumb_h = max(1, round(height * thumb_w / width))
    cells = []
    for cluster_id in range(k):
        mask = np.where(labels == cluster_id, 255, 0).astype(np.uint8)
        thumb = cv2.resize(mask, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        cell = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        cv2.putText(cell, f"Cụm {cluster_id}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cells.append(cell)
    columns = min(3, k)
    rows = (k + columns - 1) // columns
    blank = np.zeros_like(cells[0])
    grid_rows = []
    for row in range(rows):
        row_cells = cells[row * columns : (row + 1) * columns]
        row_cells += [blank] * (columns - len(row_cells))
        grid_rows.append(np.hstack(row_cells))
    return np.vstack(grid_rows)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    return core_clean_mask(mask, median_on=False, opening_on=False, closing_on=False,
                           largest_component=True)[2]


def clean_mask(mask: np.ndarray, median_size: int, morphology_size: int, largest: bool) -> np.ndarray:
    return core_clean_mask(mask, median_size=median_size, morphology_size=morphology_size,
                           largest_component=largest)[2]


def save_segmentation(image: np.ndarray, mask: np.ndarray, out_dir: Path, stem: str) -> None:
    write_image(out_dir / f"{stem}_mask.png", mask)
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask
    write_image(out_dir / f"{stem}_transparent.png", rgba)
    overlay = image.copy()
    tint = np.zeros_like(image)
    tint[:, :] = (30, 220, 70)
    selected = mask > 0
    blended = cv2.addWeighted(image, 0.45, tint, 0.55, 0)
    overlay[selected] = blended[selected]
    write_image(out_dir / f"{stem}_overlay.png", overlay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tách đối tượng bằng K-Means. Cụm được chọn sẽ thành mặt nạ đối tượng.")
    parser.add_argument("image", type=Path, help="Đường dẫn ảnh đầu vào")
    parser.add_argument("--k", type=int, default=3, help="Số cụm (mặc định: 3)")
    parser.add_argument("--features", choices=["color", "color_xy"], default="color", help="Đặc trưng màu hoặc màu + tọa độ")
    parser.add_argument("--spatial-weight", type=float, default=0.25, help="Trọng số tọa độ khi dùng color_xy (mặc định: 0.25)")
    parser.add_argument("--cluster", type=int, help="Chọn số thứ tự cụm làm đối tượng; xem ảnh _labels.png")
    parser.add_argument("--seed", nargs=2, type=int, metavar=("X", "Y"), help="Chọn cụm bằng tọa độ điểm thuộc đối tượng")
    parser.add_argument("--median", type=int, default=5, help="Kích thước lọc trung vị lẻ; dùng 1 để bỏ qua")
    parser.add_argument("--morphology", type=int, default=5, help="Kích thước kernel mở/đóng; dùng 1 để bỏ qua")
    parser.add_argument("--largest-component", action="store_true", help="Chỉ giữ thành phần liên thông lớn nhất")
    parser.add_argument("--compare", action="store_true", help="So sánh k = 2, 3, 4, 5 trên hai loại đặc trưng")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Thư mục lưu kết quả (mặc định: output)")
    parser.add_argument("--random-seed", type=int, default=42, help="Hạt giống để kết quả có thể lặp lại")
    return parser.parse_args()


def run_compare(image: np.ndarray, args: argparse.Namespace, base_name: str) -> None:
    out_dir = args.output / f"{base_name}_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    previews = []
    for mode in ("color", "color_xy"):
        for k in (2, 3, 4, 5):
            labels, compactness = cluster_image(image, k, mode, args.spatial_weight, args.random_seed)
            name = f"{mode}_k{k}"
            write_image(out_dir / f"{name}_labels.png", label_visualization(labels, k))
            write_image(out_dir / f"{name}_masks.png", cluster_masks(labels, k))
            counts = np.bincount(labels.ravel(), minlength=k)
            row = {"features": mode, "k": k, "compactness": compactness}
            row.update({f"cluster_{i}_percent": round(100 * counts[i] / labels.size, 2) for i in range(k)})
            records.append(row)
            preview = cv2.resize(label_visualization(labels, k), (320, max(1, round(image.shape[0] * 320 / image.shape[1]))))
            cv2.putText(preview, f"{mode}, k={k}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            previews.append(preview)
    sheet = np.vstack([np.hstack(previews[:4]), np.hstack(previews[4:])])
    write_image(out_dir / "comparison.png", sheet)
    fieldnames = ["features", "k", "compactness"] + [f"cluster_{i}_percent" for i in range(5)]
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"Đã lưu bảng so sánh: {out_dir / 'comparison.png'}")
    print(f"Đã lưu số liệu:       {out_dir / 'metrics.csv'}")
    print("Mỗi ảnh *_masks.png hiển thị mặt nạ của từng cụm để đối chiếu.")


def main() -> None:
    args = parse_args()
    if args.k < 2:
        raise SystemExit("--k phải lớn hơn hoặc bằng 2")
    if args.median < 1 or (args.median > 1 and args.median % 2 == 0):
        raise SystemExit("--median phải là số lẻ dương")
    if args.morphology < 1:
        raise SystemExit("--morphology phải lớn hơn hoặc bằng 1")
    if not np.isfinite(args.spatial_weight) or args.spatial_weight < 0:
        raise SystemExit("--spatial-weight phải hữu hạn và không âm")
    if not 0 <= args.random_seed <= 2**31 - 1:
        raise SystemExit("--random-seed phải từ 0 đến 2147483647")
    try:
        image = read_image(args.image)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Không đọc được ảnh: {exc}") from exc
    pixels = image.shape[0] * image.shape[1]
    if (args.compare and pixels < 5) or (not args.compare and args.k > pixels):
        raise SystemExit("Ảnh không đủ pixel cho số cụm yêu cầu (so sánh cần ít nhất 5 pixel).")
    base_name = args.image.stem
    if args.compare:
        run_compare(image, args, base_name)
        return

    labels, compactness = cluster_image(image, args.k, args.features, args.spatial_weight, args.random_seed)
    out_dir = args.output / f"{base_name}_{args.features}_k{args.k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_image(out_dir / f"{base_name}_labels.png", label_visualization(labels, args.k))
    write_image(out_dir / f"{base_name}_cluster_masks.png", cluster_masks(labels, args.k))
    counts = np.bincount(labels.ravel(), minlength=args.k)
    print(f"K-Means hoàn tất; compactness = {compactness:.2f}")
    for cluster_id, count in enumerate(counts):
        print(f"  Cụm {cluster_id}: {100 * count / labels.size:.2f}% số pixel")

    height, width = labels.shape
    if args.seed:
        x, y = args.seed
        if not (0 <= x < width and 0 <= y < height):
            raise SystemExit(f"Tọa độ seed nằm ngoài ảnh ({width}x{height})")
        selected_cluster = int(labels[y, x])
        print(f"Điểm ({x}, {y}) thuộc cụm {selected_cluster}.")
    elif args.cluster is not None:
        selected_cluster = args.cluster
    else:
        print(f"Mở ảnh nhãn cụm: {out_dir / f'{base_name}_labels.png'}")
        print("Nhập số cụm của đối tượng (được ghi trên ảnh nhãn).")
        try:
            selected_cluster = int(input("Chọn cụm: "))
        except (ValueError, EOFError):
            raise SystemExit("Không nhận được số cụm. Chạy lại với --cluster N hoặc --seed X Y.")
    if not 0 <= selected_cluster < args.k:
        raise SystemExit(f"--cluster phải nằm trong khoảng 0 đến {args.k - 1}")

    raw_mask = np.where(labels == selected_cluster, 255, 0).astype(np.uint8)
    mask = clean_mask(raw_mask, args.median, args.morphology, args.largest_component)
    stem = f"{base_name}_object_cluster{selected_cluster}"
    save_segmentation(image, mask, out_dir, stem)
    print(f"Đã lưu mặt nạ, ảnh PNG trong suốt và ảnh phủ tại: {out_dir}")


if __name__ == "__main__":
    main()
