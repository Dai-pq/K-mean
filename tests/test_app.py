from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from samples import SAMPLE_OPTIONS


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        self.event = None
        self.component = patch('streamlit_image_coordinates.streamlit_image_coordinates',
                               side_effect=self.next_event)
        self.component.start()
        self.addCleanup(self.component.stop)
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=45)
        self.app.run()
        self.assert_clean()

    def next_event(self, *args, **kwargs):
        event, self.event = self.event, None
        return event

    def assert_clean(self):
        self.assertEqual([item.message for item in self.app.exception], [])

    def button(self, label):
        return next(item for item in self.app.button if item.label == label)

    def select(self, label, value):
        next(item for item in self.app.selectbox if item.label == label).select(value).run()
        self.assert_clean()

    def upload(self, image_bytes, ground_truth=None):
        uploaded = BytesIO(image_bytes)
        uploaded.name = 'test.png'
        gt = None
        if ground_truth is not None:
            gt = BytesIO(ground_truth)
            gt.name = 'truth.png'
        def uploader(label, **kwargs):
            return gt if label == 'Ground Truth (tùy chọn)' else uploaded
        with patch('streamlit.file_uploader', side_effect=uploader):
            self.select('Ảnh mẫu', 'Tải ảnh của bạn')

    def test_all_samples_and_opencv(self):
        for label in SAMPLE_OPTIONS:
            self.select('Ảnh mẫu', label)
            self.assertEqual(len(self.app.get('download_button')), 3)
        self.select('Cài đặt K-Means', 'OpenCV')
        self.select('Không gian màu', 'HSV')
        next(item for item in self.app.radio if item.label == 'Đặc trưng').set_value('Color + XY').run()
        self.assert_clean()

    def test_scaled_click_correction_and_undo(self):
        self.button('Xóa điểm chọn').click().run()
        self.event = dict(x=480, y=340, width=960, height=640, unix_time=1)
        self.app.run()
        self.assert_clean()
        self.assertEqual(self.app.session_state.fg_points, [(240, 170)])
        self.app.radio(key='click_mode').set_value('Nền · loại cụm').run()
        self.event = dict(x=480, y=340, width=960, height=640, unix_time=2)
        self.app.run()
        self.assert_clean()
        self.assertEqual(self.app.session_state.fg_points, [])
        self.assertEqual(self.app.session_state.bg_points, [(240, 170)])
        self.button('↶ Hoàn tác điểm chọn').click().run()
        self.assert_clean()
        self.assertEqual(self.app.session_state.fg_points, [(240, 170)])
        self.assertEqual(self.app.session_state.bg_points, [])
        self.button('Xóa điểm chọn').click().run()
        self.assertTrue(self.button('↶ Hoàn tác điểm chọn').disabled)

    def test_comparison_table_and_postprocessing(self):
        self.button('▶ Chạy 8 cấu hình so sánh').click().run()
        self.assert_clean()
        self.assertEqual(len(self.app.dataframe), 1)
        table = self.app.dataframe[0].value
        self.assertEqual(len(table), 8)
        self.assertIn('IoU %', table.columns)
        next(item for item in self.app.checkbox if item.label == 'Chỉ giữ vùng lớn nhất').check().run()
        self.assert_clean()
        self.assertEqual(len(self.app.dataframe[0].value), 8)

    def test_upload_mode_waits_for_image(self):
        self.select('Ảnh mẫu', 'Tải ảnh của bạn')
        self.assertTrue(any('Chọn ảnh JPG/PNG' in item.value for item in self.app.info))
        self.assertEqual(len(self.app.get('download_button')), 0)

    def test_corrupt_upload_shows_error(self):
        self.upload(b'not an image')
        self.assertTrue(any('JPG/PNG' in item.value for item in self.app.error))

    def test_ground_truth_mismatch_not_scored(self):
        image = BytesIO()
        Image.new('RGB', (80, 60), (255, 0, 0)).save(image, format='PNG')
        truth = BytesIO()
        Image.new('L', (40, 30), 255).save(truth, format='PNG')
        self.upload(image.getvalue(), truth.getvalue())
        self.assertTrue(any('cùng kích thước' in item.value for item in self.app.warning))
        self.assertFalse(any('Ground Truth' in item.label for item in self.app.metric))

    def test_tiny_upload_adjusts_k_and_comparison(self):
        image = BytesIO()
        Image.fromarray(np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)).save(image, format='PNG')
        # Patch stays active for every rerun while testing this uploaded source.
        uploaded = BytesIO(image.getvalue())
        uploaded.name = 'tiny.png'
        with patch('streamlit.file_uploader', side_effect=lambda label, **kwargs:
                   uploaded if label == 'Chọn ảnh JPG hoặc PNG' else None):
            self.select('Ảnh mẫu', 'Tải ảnh của bạn')
            self.assertTrue(any('giảm từ 3 xuống 2' in item.value for item in self.app.warning))
            self.button('▶ Chạy 2 cấu hình so sánh').click().run()
            self.assert_clean()
            self.assertEqual(len(self.app.dataframe[0].value), 2)


if __name__ == '__main__':
    unittest.main()
