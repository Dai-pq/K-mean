from io import BytesIO
import unittest

import cv2
import numpy as np
from PIL import Image

from image_utils import as_png_bytes, build_exports, map_click, read_image_bytes, resize_for_processing
from kmeans_core import (NUMPY_ALGORITHM, _kmeans_numpy, choose_clusters,
                         clean_mask, color_features, run_kmeans, score_mask)
from samples import make_sample


class ImageTests(unittest.TestCase):
    def test_click_uses_display_dimensions(self):
        for display_w, display_h in ((960, 640), (240, 160), (480, 320)):
            with self.subTest(display_w=display_w):
                event = dict(x=display_w / 2, y=display_h / 2, width=display_w, height=display_h)
                self.assertEqual(map_click(event, (320, 480)), (240, 160))

    def test_click_clamps_edges(self):
        self.assertEqual(map_click(dict(x=960, y=-1, width=960, height=640), (320, 480)), (479, 0))

    def test_resize_thin_images(self):
        for shape in ((1, 2000, 3), (2000, 1, 3)):
            result = resize_for_processing(np.zeros(shape, dtype=np.uint8))
            self.assertEqual(min(result.shape[:2]), 1)
            self.assertEqual(max(result.shape[:2]), 560)

    def test_exports_preserve_original_pixels_and_alpha(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 256, (600, 900, 3), dtype=np.uint8)
        mask = np.zeros((60, 90), dtype=np.uint8)
        mask[:, :45] = 255
        full_mask, rgba, composite = build_exports(image, mask, (255, 255, 255))
        original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(composite[:, :450], original_rgb[:, :450])
        self.assertTrue(np.all(composite[:, 450:] == 255))
        np.testing.assert_array_equal(rgba[:, :, :3], original_rgb)
        np.testing.assert_array_equal(rgba[:, :, 3], full_mask)
        for array in (full_mask, rgba, composite):
            decoded = np.array(Image.open(BytesIO(as_png_bytes(array))))
            np.testing.assert_array_equal(decoded, array)

    def test_custom_background_color_order(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        background = np.full((2, 3, 3), (20, 30, 200), dtype=np.uint8)
        _, _, result = build_exports(image, np.zeros((2, 3), dtype=np.uint8), background)
        np.testing.assert_array_equal(result[0, 0], (200, 30, 20))

    def test_corrupt_upload_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, 'JPG/PNG'):
            read_image_bytes(b'not an image')

    def test_exif_orientation(self):
        image = Image.new('RGB', (20, 10), (200, 30, 10))
        exif = image.getexif()
        exif[274] = 6
        data = BytesIO()
        image.save(data, format='JPEG', exif=exif)
        self.assertEqual(read_image_bytes(data.getvalue()).shape, (20, 10, 3))


class ClusteringTests(unittest.TestCase):
    def test_all_samples_spaces_and_algorithms(self):
        for name in ('plain', 'shadow', 'similar', 'multiple'):
            image, truth, seed = make_sample(name)
            image = cv2.resize(image, (120, 80), interpolation=cv2.INTER_AREA)
            truth = cv2.resize(truth, (120, 80), interpolation=cv2.INTER_NEAREST)
            point = (seed[0] // 4, seed[1] // 4)
            for space in ('RGB', 'HSV', 'CIELAB'):
                for algorithm in (NUMPY_ALGORITHM, 'OpenCV'):
                    with self.subTest(sample=name, space=space, algorithm=algorithm):
                        result = run_kmeans(image, 4, space, algorithm=algorithm)
                        labels = result['labels']
                        self.assertEqual(labels.shape, truth.shape)
                        self.assertTrue(np.all((labels >= 0) & (labels < 4)))
                        self.assertTrue(np.isfinite(result['compactness']))
                        _, _, mask = choose_clusters(labels, [point], [])
                        if name == 'multiple':
                            _, _, mask = choose_clusters(labels, [point, (80, 38)], [])
                        iou, dice = score_mask(mask, truth)
                        self.assertGreater(iou, 0.85)
                        self.assertGreater(dice, 0.9)

    def test_seed_reproducibility_with_xy(self):
        image = cv2.resize(make_sample('multiple')[0], (90, 60))
        for algorithm in (NUMPY_ALGORITHM, 'OpenCV'):
            first = run_kmeans(image, 5, use_xy=True, algorithm=algorithm)
            second = run_kmeans(image, 5, use_xy=True, algorithm=algorithm)
            np.testing.assert_array_equal(first['labels'], second['labels'])
            self.assertEqual(first['compactness'], second['compactness'])

    def test_invalid_inputs_fail_before_opencv(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        cases = (dict(k=5), dict(k=1), dict(k=2, spatial_weight=float('nan')),
                 dict(k=2, spatial_weight=-1), dict(k=2, algorithm='unknown'), dict(k=2, seed=-1))
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_kmeans(image, **kwargs)
        with self.assertRaises(ValueError):
            run_kmeans(np.zeros((0, 0, 3), dtype=np.uint8), 2)

    def test_uniform_and_tiny_images(self):
        for algorithm in (NUMPY_ALGORITHM, 'OpenCV'):
            for shape in ((1, 2, 3), (1, 10, 3), (10, 1, 3)):
                image = np.full(shape, 120, dtype=np.uint8)
                result = run_kmeans(image, 2, algorithm=algorithm)
                self.assertLess(result['compactness'], 1e-6)

    def test_multiple_initializations_never_worse_than_first(self):
        features = np.random.default_rng(2).random((400, 5), dtype=np.float32)
        first = _kmeans_numpy(features, 5, 42, n_init=1)
        best = _kmeans_numpy(features, 5, 42, n_init=3)
        self.assertLessEqual(best[2], first[2])

    def test_hue_wrap_and_grayscale(self):
        hsv = np.array([[[0, 255, 255], [179, 255, 255], [90, 255, 255], [60, 0, 128], [140, 0, 128]]], dtype=np.uint8)
        features = color_features(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 'HSV', False, 0.25)
        self.assertLess(np.linalg.norm(features[0] - features[1]), 0.04)
        self.assertGreater(np.linalg.norm(features[0] - features[2]), 0.9)
        np.testing.assert_array_equal(features[3], features[4])


class MaskTests(unittest.TestCase):
    def test_component_filter_preserves_separate_objects(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[2:12, 2:12] = 255
        mask[20:35, 20:35] = 255
        mask[0, 39] = 255
        _, _, filtered = clean_mask(mask, median_on=False, opening_on=False, closing_on=False,
                                    min_area_fraction=0.01)
        self.assertEqual(np.count_nonzero(filtered), 325)
        _, _, largest = clean_mask(mask, median_on=False, opening_on=False, closing_on=False,
                                   largest_component=True)
        self.assertEqual(np.count_nonzero(largest), 225)

    def test_mask_scores_and_shape_check(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        self.assertEqual(score_mask(mask, mask), (1.0, 1.0))
        self.assertEqual(score_mask(mask, np.full_like(mask, 255)), (0.0, 0.0))
        with self.assertRaises(ValueError):
            score_mask(mask, np.zeros((10, 1), dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
