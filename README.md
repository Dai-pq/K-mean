# K-Means Studio — Tách nền và đối tượng

Dự án môn Xử lý ảnh và Thị giác máy tính. Giao diện Streamlit cho phép tải ảnh, chọn cụm bằng click, xem pipeline xử lý, so sánh tham số và tải kết quả. CLI `main.py` ban đầu vẫn được giữ lại.

## Bước 1 — Cài đặt

Cần Python 3.10 trở lên. Mở PowerShell tại thư mục này:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường, dùng trực tiếp `.\.venv\Scripts\python.exe` như các lệnh sau:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Môi trường `.venv` không thể sao chép nguyên vẹn giữa các máy hoặc sau khi di chuyển/gỡ Python. Khi launcher bị lỗi, hãy tạo lại môi trường với Python đang cài. Trên máy hiện tại, có thể dùng `powershell -ExecutionPolicy Bypass -File .\run.ps1`; script có cấu hình Python dự phòng trong `.python-path` (tệp cục bộ, không đưa vào Git) và tận dụng thư viện đã cài. Có thể chỉ định Python khác bằng `-PythonPath "C:\duong-dan\python.exe"`.

## Bước 2 — Mở giao diện

```powershell
py -m streamlit run app.py
```

Chọn một trong bốn ảnh mẫu hoặc tải ảnh JPG/PNG. Ảnh mẫu được sinh ngay trong `samples.py` và có mặt nạ chuẩn để tính IoU/Dice.

## Bước 3 — Phân cụm và chọn vùng

1. Chỉnh K từ 2 đến 10.
2. Chọn RGB, HSV hoặc CIELAB; chọn `Color` hoặc `Color + XY`.
3. Với `Color + XY`, điều chỉnh trọng số không gian α.
4. Chọn K-Means NumPy tự cài đặt hoặc OpenCV.
5. Click trên vật thể để thêm cụm vào mặt nạ. Click nhiều điểm để gộp các cụm màu khác nhau. Chuyển sang chế độ click nền để loại cụm nền.
6. Click mới có thể đổi vai trò cụm đã chọn trước đó. Dùng **Hoàn tác điểm chọn** để phục hồi cả các điểm bị thay thế, hoặc **Xóa điểm chọn** để bắt đầu lại.

Ảnh được xử lý ở cạnh dài tối đa 560 pixel để giao diện phản hồi nhanh. Tọa độ click được quy đổi theo kích thước hiển thị. Mask được phóng bằng nearest-neighbor; PNG Alpha và ảnh ghép lấy pixel đối tượng trực tiếp từ ảnh gốc để giữ chi tiết. Biên mặt nạ vẫn bị giới hạn bởi độ phân giải xử lý.

## Bước 4 — Quan sát pipeline và hậu xử lý

Trang `Tách nền` hiển thị năm bước: ảnh gốc → vùng tô theo màu trung bình cụm → mặt nạ thô → mặt nạ sau lọc → ảnh ghép nền. Sidebar cho bật/tắt lọc trung vị, Opening, Closing, giữ thành phần lớn nhất và ngưỡng diện tích.

Tải ba đầu ra: mặt nạ nhị phân, ảnh PNG có kênh Alpha và ảnh ghép với nền trắng, xanh hoặc ảnh nền tùy chọn.

## Bước 5 — So sánh và đánh giá

Trang `So sánh & đánh giá` chạy 8 cấu hình: K = 2, 3, 4, 5 kết hợp `Color` và `Color + XY`. Các điểm click hiện tại được dùng làm seed chọn vùng cho từng cấu hình. Bảng hiển thị thời gian chạy, số vòng lặp/giới hạn lặp và compactness. Với ảnh mẫu, app tính IoU và Dice.

Ảnh tải lên có thể kèm một tệp Ground Truth tùy chọn (vùng đối tượng sáng/trắng, nền tối/đen) để tính IoU/Dice. Ground Truth phải cùng kích thước ảnh gốc sau khi xoay theo EXIF; tệp khác kích thước được báo và bỏ qua, không tự kéo giãn. Điểm được tính trên ảnh xử lý tối đa 560 px. Nếu không tải mặt nạ chuẩn, app chỉ hiển thị thời gian, số vòng lặp và compactness.

Thời gian hiển thị là thời gian phân cụm khi tính lần đầu, không gồm đọc ảnh, tạo đặc trưng, hậu xử lý hay xuất PNG. Cache được dùng lại khi tương tác. Compactness chỉ nên đối chiếu với cùng không gian màu, đặc trưng và trọng số; thêm XY làm thay đổi bài toán tối ưu.

## Thuật toán

- `kmeans_core.py`: tự cài đặt K-Means++ bằng NumPy (khởi tạo tâm, khoảng cách Euclidean, gán nhãn và cập nhật tâm đến hội tụ). Có thể đối chiếu với `cv2.kmeans`.
- Cả hai cài đặt dùng 3 lần khởi tạo, tối đa 40 vòng/lần, ngưỡng dịch chuyển tâm `0.0001`. NumPy kiểm tra tổng dịch chuyển các tâm; OpenCV dùng tiêu chí của thư viện. Hai bên không bảo đảm có cùng nhãn hoặc số vòng. K phải từ 2 đến số pixel ảnh; giao diện tự giảm K khi ảnh quá nhỏ.
- Màu và tọa độ được chuẩn hóa về `[0, 1]`; tọa độ được nhân trọng số α trước khi ghép với màu.
- HSV dùng biểu diễn Hue theo sin/cos có trọng số saturation, tránh khoảng cách giả giữa hai sắc đỏ tại Hue 0 và 179.
- Median loại nhiễu điểm; Opening là erosion rồi dilation; Closing là dilation rồi erosion.
- Connected components cho phép giữ vùng lớn nhất hoặc giữ các vùng trên ngưỡng diện tích.

K-Means chỉ gom pixel theo đặc trưng, không tự biết “đối tượng” là gì. Vì vậy ứng dụng dùng thao tác click để chỉ định cụm foreground/background. K nhỏ có thể nhập nhằng vật thể với nền; K lớn có thể chia vật thể thành nhiều cụm.

## Cấu trúc

- `app.py`: giao diện Streamlit, tương tác click, pipeline, so sánh và tải kết quả.
- `kmeans_core.py`: đặc trưng màu, K-Means NumPy/OpenCV, hậu xử lý và metrics.
- `samples.py`: bốn ảnh demo và ground truth tổng hợp.
- `main.py`: bản dòng lệnh giữ từ bước khởi đầu.
- `image_utils.py`: đọc ảnh có EXIF, resize, đổi tọa độ click, xuất ảnh gốc.
- `run.ps1`: chạy ứng dụng hoặc test trên Windows.
- `tests/`: test thuật toán, ảnh xuất, CLI và tương tác Streamlit bằng AppTest.

## Kiểm tra

Không cần cài thêm pytest:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Hoặc dùng launcher có Python dự phòng:
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Mode test
```

Test bao gồm bốn ảnh mẫu với RGB/HSV/CIELAB và cả hai thuật toán, seed lặp lại, click khi ảnh co giãn, hoàn tác, so sánh, ảnh nhỏ/mỏng/hỏng, EXIF, Ground Truth sai kích thước, pixel ảnh ghép và kênh alpha. AppTest mô phỏng sự kiện component click; vẫn cần kiểm tra hiển thị thực tế trong trình duyệt khi thay đổi CSS hoặc component.
