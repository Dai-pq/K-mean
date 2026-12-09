from __future__ import annotations

import hashlib

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from image_utils import as_png_bytes, build_exports, map_click, read_image_bytes, resize_for_processing
from kmeans_core import choose_clusters, clean_mask, color_composite, palette_labels, run_kmeans, score_mask
from samples import SAMPLE_OPTIONS, make_sample


st.set_page_config(page_title="K-Means Studio | Tách nền", page_icon="🧩", layout="wide")
st.markdown(
    """
    <style>
      .block-container {max-width: 1450px; padding-top: 1.4rem; padding-bottom: 3rem;}
      .hero {padding: 1.3rem 1.5rem; border-radius: 18px; background: linear-gradient(120deg,#112b43,#225b69); color:#fff; margin-bottom:1rem;}
      .hero h1 {margin:0 0 .3rem 0; font-size:2rem;} .hero p {margin:0; color:#d4e8ee;}
      [data-testid="stMetric"] {background:#f5f8fb; padding:.7rem; border-radius:12px;}
      .hint {color:#627386; font-size:.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_segmentation(image: np.ndarray, k: int, color_space: str, use_xy: bool, weight: float, algorithm: str, seed: int):
    return run_kmeans(image, k, color_space=color_space, use_xy=use_xy,
                      spatial_weight=weight, algorithm=algorithm, seed=seed)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_compare(image: np.ndarray, color_space: str, weight: float, algorithm: str, seed: int):
    rows = []
    for k in range(2, min(5, image.shape[0] * image.shape[1]) + 1):
        for use_xy in (False, True):
            rows.append((k, use_xy, cached_segmentation(image, k, color_space, use_xy, weight, algorithm, seed)))
    return rows


@st.cache_data(show_spinner=False, max_entries=16)
def cached_read_image(data: bytes, grayscale: bool = False) -> np.ndarray:
    return read_image_bytes(data, grayscale)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_exports(image: np.ndarray, mask: np.ndarray, background):
    return tuple(as_png_bytes(output) for output in build_exports(image, mask, background))


def load_upload(upload, grayscale: bool = False):
    try:
        return cached_read_image(upload.getvalue(), grayscale)
    except ValueError as exc:
        st.error(f"{upload.name}: {exc}")
        st.stop()


def clear_selection():
    st.session_state.fg_points = []
    st.session_state.bg_points = []
    st.session_state.selection_history = []
    st.session_state.last_click = None
    st.session_state.selection_epoch = st.session_state.get("selection_epoch", 0) + 1


def undo_selection():
    history = st.session_state.get("selection_history", [])
    if history:
        fg_points, bg_points = history.pop()
        st.session_state.fg_points = fg_points
        st.session_state.bg_points = bg_points
        st.session_state.last_click = None
        st.session_state.selection_epoch = st.session_state.get("selection_epoch", 0) + 1


def centroid_view(image_bgr: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    clustered = np.zeros_like(image_bgr)
    for cluster_id in range(k):
        selected = labels == cluster_id
        if np.any(selected):
            clustered[selected] = np.mean(image_bgr[selected], axis=0).astype(np.uint8)
    return cv2.cvtColor(clustered, cv2.COLOR_BGR2RGB)


def show_score(label: str, pred: np.ndarray, gt: np.ndarray):
    iou, dice = score_mask(pred, gt)
    st.metric(label, f"IoU {iou * 100:.1f}% · Dice {dice * 100:.1f}%")


st.markdown(
    '<div class="hero"><h1>🧩 K-Means Studio</h1><p>Phân cụm màu, chọn đối tượng bằng click và quan sát từng bước xử lý mặt nạ.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("1 · Ảnh đầu vào")
    sample_label = st.selectbox("Ảnh mẫu", list(SAMPLE_OPTIONS.keys()) + ["Tải ảnh của bạn"])
    uploaded = st.file_uploader("Chọn ảnh JPG hoặc PNG", type=["jpg", "jpeg", "png"]) if sample_label == "Tải ảnh của bạn" else None
    gt_upload = st.file_uploader("Ground Truth (tùy chọn)", type=["png", "jpg", "jpeg"], key="ground_truth_upload") if sample_label == "Tải ảnh của bạn" else None
    gt_original = None
    default_seed = None
    if sample_label == "Tải ảnh của bạn":
        if uploaded is None:
            st.info("Chọn ảnh JPG/PNG để bắt đầu tách nền.")
            st.stop()
        rgb = load_upload(uploaded)
        image_original = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        source_name = uploaded.name.rsplit(".", 1)[0]
        if gt_upload is not None:
            gt_candidate = load_upload(gt_upload, grayscale=True)
            if gt_candidate.shape != image_original.shape[:2]:
                st.warning("Ground Truth phải cùng kích thước với ảnh gốc sau khi xoay theo EXIF. Tệp này chưa được dùng để tính IoU/Dice.")
            else:
                gt_original = np.where(gt_candidate > 127, 255, 0).astype(np.uint8)
    else:
        sample_key = SAMPLE_OPTIONS.get(sample_label, "plain")
        image_original, gt_original, default_seed = make_sample(sample_key)
        source_name = sample_key

    st.header("2 · K-Means")
    k = st.slider("Số cụm K", 2, 10, 3)
    color_space = st.selectbox("Không gian màu", ["RGB", "HSV", "CIELAB"], index=2)
    feature_label = st.radio("Đặc trưng", ["Color", "Color + XY"], horizontal=True)
    use_xy = feature_label == "Color + XY"
    if use_xy:
        spatial_weight = st.slider("Trọng số không gian α", 0.0, 1.0, 0.25, 0.05)
    else:
        spatial_weight = 0.25
    algorithm = st.selectbox("Cài đặt K-Means", ["NumPy tự cài đặt", "OpenCV"], help="NumPy dùng K-Means++ và lặp gán nhãn/cập nhật tâm. OpenCV dùng cv2.kmeans.")

    st.header("3 · Hậu xử lý")
    median_on = st.checkbox("Lọc trung vị", True)
    median_size = st.select_slider("Kernel median", options=[3, 5, 7, 9], value=5, disabled=not median_on)
    opening_on = st.checkbox("Opening · bỏ đốm nhiễu", True)
    closing_on = st.checkbox("Closing · lấp lỗ nhỏ", True)
    morphology_on = opening_on or closing_on
    morphology_size = st.select_slider("Kernel morphology", options=[3, 5, 7, 9, 11], value=5, disabled=not morphology_on)
    largest_component = st.checkbox("Chỉ giữ vùng lớn nhất", False)
    min_area_pct = st.slider("Ngưỡng diện tích vùng (%)", 0, 10, 0, 1, help="Loại các vùng nhỏ hơn ngưỡng này. 0 giữ mọi vùng.")


working_image = resize_for_processing(image_original)
pixel_count = working_image.shape[0] * working_image.shape[1]
if pixel_count < 2:
    st.error("Ảnh cần có ít nhất 2 pixel để chạy K-Means.")
    st.stop()
if k > pixel_count:
    st.warning(f"Ảnh xử lý chỉ có {pixel_count} pixel. K được giảm từ {k} xuống {pixel_count}.")
    k = pixel_count
if gt_original is not None:
    gt_working = cv2.resize(gt_original, (working_image.shape[1], working_image.shape[0]), interpolation=cv2.INTER_NEAREST)
else:
    gt_working = None

image_digest = hashlib.sha1(image_original.tobytes()).hexdigest()[:12]
image_key = f"{source_name}_{image_original.shape}_{image_digest}"
if st.session_state.get("image_key") != image_key:
    st.session_state.image_key = image_key
    st.session_state.fg_points = [default_seed] if default_seed else []
    st.session_state.bg_points = []
    st.session_state.last_click = None
    st.session_state.selection_history = []
    st.session_state.click_mode = "Đối tượng · thêm cụm"

with st.sidebar:
    st.header("4 · Chọn vùng bằng click")
    st.radio("Click sẽ", ["Đối tượng · thêm cụm", "Nền · loại cụm"], key="click_mode")
    st.button("↶ Hoàn tác điểm chọn", disabled=not st.session_state.get("selection_history"),
              on_click=undo_selection, use_container_width=True)
    st.button("Xóa điểm chọn", on_click=clear_selection, use_container_width=True)
    st.caption(f"Điểm đối tượng: {len(st.session_state.fg_points)} · Điểm nền: {len(st.session_state.bg_points)}")

result = cached_segmentation(working_image, k, color_space, use_xy, spatial_weight, algorithm, 42)
labels = result["labels"]

tab_pipeline, tab_compare, tab_about = st.tabs(["🪄 Tách nền", "📊 So sánh & đánh giá", "📘 Cách hoạt động"])

with tab_pipeline:
    st.subheader("Click vào đối tượng hoặc nền để chọn cụm")
    st.markdown('<div class="hint">Click một hay nhiều điểm trên ảnh. Điểm đối tượng sẽ thêm cụm vào mặt nạ; điểm nền sẽ loại cụm đó. Ảnh được thu nhỏ tối đa 560 px để xử lý nhanh.</div>', unsafe_allow_html=True)
    col_click, col_palette = st.columns([1.25, 1])
    with col_click:
        click_rgb = cv2.cvtColor(working_image, cv2.COLOR_BGR2RGB)
        click_display = click_rgb.copy()
        for x, y in st.session_state.fg_points:
            cv2.drawMarker(click_display, (x, y), (40, 235, 100), cv2.MARKER_CROSS, 18, 2)
        for x, y in st.session_state.bg_points:
            cv2.drawMarker(click_display, (x, y), (255, 90, 60), cv2.MARKER_TILTED_CROSS, 18, 2)
        event = streamlit_image_coordinates(
            click_display,
            width="stretch",
            key=f"click_{image_key}_{st.session_state.get('selection_epoch', 0)}",
            cursor="crosshair",
        )
        if isinstance(event, dict) and event.get("x") is not None and event.get("y") is not None:
            event_id = (event.get("unix_time"), int(event["x"]), int(event["y"]))
            if event_id != st.session_state.last_click:
                point = map_click(event, working_image.shape[:2])
                dest = "fg_points" if st.session_state.click_mode.startswith("Đối tượng") else "bg_points"
                opposite = "bg_points" if dest == "fg_points" else "fg_points"
                snapshot = (st.session_state.fg_points.copy(), st.session_state.bg_points.copy())
                # Click mới quyết định vai trò của cụm; có thể hoàn tác toàn bộ thay đổi.
                cluster_id = labels[point[1], point[0]]
                st.session_state[opposite] = [(x, y) for x, y in st.session_state[opposite]
                                              if labels[y, x] != cluster_id]
                points = st.session_state[dest]
                if point not in points:
                    points.append(point)
                    st.session_state[dest] = points[-30:]
                if snapshot != (st.session_state.fg_points, st.session_state.bg_points):
                    history = st.session_state.get("selection_history", [])
                    st.session_state.selection_history = (history + [snapshot])[-60:]
                st.session_state.last_click = event_id
                st.rerun()
    with col_palette:
        st.image(palette_labels(labels, k), caption="Bản đồ cụm · mỗi màu là một nhãn K-Means", use_container_width=True)
        counts = np.bincount(labels.ravel(), minlength=k)
        st.caption("Tỷ lệ pixel: " + " · ".join(f"C{i} {100 * n / labels.size:.0f}%" for i, n in enumerate(counts)))

    fg_ids, bg_ids, raw_mask = choose_clusters(labels, st.session_state.fg_points, st.session_state.bg_points)
    median_mask, morphology_mask, final_mask = clean_mask(
        raw_mask,
        median_on=median_on,
        median_size=median_size,
        opening_on=opening_on,
        closing_on=closing_on,
        morphology_size=morphology_size,
        largest_component=largest_component,
        min_area_fraction=min_area_pct / 100,
    )
    if fg_ids:
        st.info(f"Cụm đối tượng đã chọn: {sorted(fg_ids - bg_ids)} · Cụm bị loại theo điểm nền: {sorted(bg_ids)}")
        if fg_ids & bg_ids:
            st.warning("Một số điểm đối tượng và nền thuộc cùng cụm sau khi đổi tham số. Click lại để chọn vai trò của cụm, hoặc tăng K để tách màu.")
    else:
        st.warning("Click vào một điểm trên đối tượng để tạo mặt nạ. Có thể thêm nhiều điểm để chọn nhiều cụm.")

    st.markdown("### Pipeline 5 bước")
    stage1, stage2, stage3, stage4, stage5 = st.columns(5)
    with stage1:
        st.image(cv2.cvtColor(working_image, cv2.COLOR_BGR2RGB), caption="1 · Ảnh gốc", use_container_width=True)
    with stage2:
        st.image(centroid_view(working_image, labels, k), caption="2 · Màu tâm cụm", use_container_width=True)
    with stage3:
        st.image(raw_mask, caption="3 · Mặt nạ thô", use_container_width=True, clamp=True)
    with stage4:
        st.image(final_mask, caption="4 · Sau lọc & morphology", use_container_width=True, clamp=True)

    st.markdown("### Xuất kết quả")
    bg_choice = st.selectbox("Nền thay thế", ["Trắng", "Xanh lá", "Ảnh tải lên"])
    bg_upload = st.file_uploader("Ảnh nền phong cảnh", type=["jpg", "jpeg", "png"], key="background_upload") if bg_choice == "Ảnh tải lên" else None
    if bg_choice == "Trắng":
        bg_bgr = (255, 255, 255)
        export_background = bg_bgr
        composite = color_composite(working_image, final_mask, bg_bgr)
    elif bg_choice == "Xanh lá":
        bg_bgr = (70, 170, 70)
        export_background = bg_bgr
        composite = color_composite(working_image, final_mask, bg_bgr)
    elif bg_upload:
        export_background = cv2.cvtColor(load_upload(bg_upload), cv2.COLOR_RGB2BGR)
        background = cv2.resize(export_background, (working_image.shape[1], working_image.shape[0]))
        composite = np.where((final_mask > 0)[:, :, None], working_image, background)
    else:
        export_background = (238, 238, 238)
        composite = color_composite(working_image, final_mask, (238, 238, 238))
    composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
    with stage5:
        st.image(composite_rgb, caption="5 · Tách nền ghép mới", use_container_width=True)

    mask_png, alpha_png, composite_png = cached_exports(image_original, final_mask, export_background)
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button("⬇ Tải Mask PNG", mask_png, f"{source_name}_mask.png", "image/png", use_container_width=True)
    with dl2:
        st.download_button("⬇ Tải PNG Alpha", alpha_png, f"{source_name}_transparent.png", "image/png", use_container_width=True)
    with dl3:
        st.download_button("⬇ Tải ảnh ghép nền", composite_png, f"{source_name}_composite.png", "image/png", use_container_width=True)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Thời gian phân cụm", f"{result['elapsed_ms']:.1f} ms")
    metric_cols[1].metric("Vòng lặp", result["iterations"])
    metric_cols[2].metric("Compactness", f"{result['compactness']:.1f}")
    metric_cols[3].metric("Pixel đối tượng", f"{100 * np.count_nonzero(final_mask) / final_mask.size:.1f}%")
    if gt_working is not None:
        score1, score2 = st.columns(2)
        with score1:
            show_score("Mặt nạ thô · Ground Truth", raw_mask, gt_working)
        with score2:
            show_score("Mặt nạ cuối · Ground Truth", final_mask, gt_working)


with tab_compare:
    st.subheader("So sánh K = 2–5 và Color / Color + XY")
    st.write("Mỗi cấu hình tự lấy cụm tại các điểm đối tượng đã click và loại các cụm tại điểm nền, rồi chạy cùng pipeline hậu xử lý.")
    compare_signature = (image_key, color_space, spatial_weight, algorithm)
    comparison_count = 2 * (min(5, pixel_count) - 1)
    if st.button(f"▶ Chạy {comparison_count} cấu hình so sánh", type="primary"):
        with st.spinner(f"Đang chạy phân cụm cho {comparison_count} cấu hình…"):
            st.session_state.compare_rows = cached_compare(working_image, color_space, spatial_weight, algorithm, 42)
            st.session_state.compare_signature = compare_signature
    if st.session_state.get("compare_signature") == compare_signature and "compare_rows" in st.session_state:
        compare_rows = st.session_state.compare_rows
        prepared_rows = []
        table = []
        for cmp_k, cmp_xy, cmp_result in compare_rows:
            cmp_fg, cmp_bg, cmp_raw = choose_clusters(cmp_result["labels"], st.session_state.fg_points, st.session_state.bg_points)
            _, _, cmp_mask = clean_mask(cmp_raw, median_on, median_size, opening_on, closing_on,
                                        morphology_size, largest_component, min_area_pct / 100)
            scores = score_mask(cmp_mask, gt_working) if gt_working is not None else None
            prepared_rows.append((cmp_k, cmp_xy, cmp_result, cmp_fg - cmp_bg, cmp_mask, scores))
            row = {"K": cmp_k, "Đặc trưng": "Color + XY" if cmp_xy else "Color", "ms": round(cmp_result["elapsed_ms"], 1), "Vòng lặp": cmp_result["iterations"], "Compactness": round(cmp_result["compactness"], 1)}
            if scores is not None:
                row.update({"IoU %": round(scores[0] * 100, 2), "Dice %": round(scores[1] * 100, 2)})
            table.append(row)
        for row_start in range(0, len(compare_rows), 2):
            cols = st.columns(2)
            for col, (cmp_k, cmp_xy, cmp_result, cmp_fg, cmp_mask, scores) in zip(cols, prepared_rows[row_start : row_start + 2]):
                with col:
                    title = f"K={cmp_k} · {'Color + XY' if cmp_xy else 'Color'}"
                    st.markdown(f"**{title}**")
                    vis1, vis2 = st.columns(2)
                    with vis1:
                        st.image(palette_labels(cmp_result["labels"], cmp_k), caption="Phân cụm", use_container_width=True)
                    with vis2:
                        st.image(cmp_mask, caption="Mặt nạ đã làm sạch", use_container_width=True, clamp=True)
                    info = f"{cmp_result['elapsed_ms']:.1f} ms · {cmp_result['iterations']} vòng · compactness {cmp_result['compactness']:.1f}"
                    if not cmp_fg:
                        info += " · click điểm đối tượng ở tab Tách nền để tạo mask so sánh"
                    st.caption(info)
                    if scores is not None:
                        iou, dice = scores
                        st.caption(f"IoU {iou * 100:.1f}% · Dice {dice * 100:.1f}%")
        st.markdown("#### Bảng thông số")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("Thời gian là thời gian phân cụm khi tính lần đầu; dữ liệu cache được dùng lại. Mỗi thuật toán chạy 3 lần khởi tạo. Compactness chỉ nên đối chiếu khi dùng cùng tập đặc trưng và trọng số.")
    else:
        st.info("Nhấn nút để chạy lưới so sánh. Với ảnh mẫu, app tính IoU và Dice tự động từ ground truth.")


with tab_about:
    st.subheader("Thuật toán và cách đọc kết quả")
    st.markdown(
        """
        **K-Means NumPy** được cài đặt trực tiếp trong `kmeans_core.py`: chọn tâm bằng K-Means++, gán pixel vào tâm gần nhất theo Euclidean, cập nhật tâm bằng trung bình và dừng khi nhãn/tâm hội tụ.

        Mỗi kênh màu được chuẩn hóa về `[0, 1]`. Với `Color + XY`, tọa độ `x / (width − 1)` và `y / (height − 1)` cũng nằm trong `[0, 1]`, rồi nhân với trọng số α trước khi nối vào vector màu.

        - **RGB**: đơn giản, nhưng khoảng cách RGB không đồng đều theo cảm nhận thị giác.
        - **HSV**: Hue được biểu diễn bằng sin/cos và nhân độ bão hòa, để hai sắc đỏ ở hai đầu miền Hue vẫn gần nhau và màu xám ít bị ảnh hưởng bởi Hue.
        - **CIELAB**: thường hữu ích khi độ sáng/bóng thay đổi; đây vẫn là phân cụm màu, chưa phải mô hình hiểu vật thể.
        - **Opening** = erosion rồi dilation, giúp xóa chấm nhiễu. **Closing** = dilation rồi erosion, giúp lấp lỗ nhỏ.

        `IoU = giao / hợp`; `Dice = 2 × giao / (diện tích dự đoán + diện tích chuẩn)`. Bốn ảnh demo có Ground Truth. Ảnh tải lên có thể kèm Ground Truth cùng kích thước để tính điểm; nếu không có, chỉ hiển thị thời gian, số vòng lặp và compactness.

        Hai thuật toán cùng dùng 3 lần khởi tạo, tối đa 40 vòng mỗi lần và ngưỡng dịch chuyển tâm 0.0001. NumPy kiểm tra tổng dịch chuyển tâm; OpenCV dùng tiêu chí riêng của thư viện, nên kết quả và số vòng có thể khác nhau. Điểm IoU/Dice được tính trên ảnh xử lý tối đa 560 px.

        K nhỏ có thể trộn vật thể với nền (under-segmentation); K lớn có thể chia một vật thể thành nhiều cụm (over-segmentation). Click nhiều điểm trên vật thể để hợp các cụm khác màu thành một mặt nạ; click nền để loại cụm nền tương ứng.
        """
    )
    with st.expander("Thử nhanh với CLI cũ"):
        st.code('py main.py "anh.jpg" --k 3 --features color_xy --seed 240 170', language="powershell")
