from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from main import read_image, write_image
from samples import make_sample


class CliTests(unittest.TestCase):
    def test_segmentation_and_comparison(self):
        with TemporaryDirectory(prefix='kmeans-test-') as directory:
            root = Path(directory)
            source = root / 'ảnh mẫu.png'
            image = cv2.resize(make_sample('plain')[0], (120, 80))
            write_image(source, image)
            script = str(Path(__file__).resolve().parents[1] / 'main.py')
            command = [sys.executable, '-B', script, str(source), '--output', str(root / 'output')]
            result = subprocess.run(command + ['--k', '3', '--seed', '60', '42'], capture_output=True,
                                    text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            masks = list((root / 'output').rglob('*_mask.png'))
            self.assertEqual(len(masks), 1)
            self.assertEqual(read_image(masks[0]).shape[:2], image.shape[:2])
            transparent = next((root / 'output').rglob('*_transparent.png'))
            alpha = cv2.imdecode(np.fromfile(str(transparent), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(alpha.shape, (80, 120, 4))
            result = subprocess.run(command + ['--compare'], capture_output=True, text=True,
                                    encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(list((root / 'output').rglob('comparison.png'))), 1)
            csv = next((root / 'output').rglob('metrics.csv')).read_text(encoding='utf-8-sig')
            self.assertEqual(len(csv.splitlines()), 9)

    def test_missing_image_is_friendly_error(self):
        script = str(Path(__file__).resolve().parents[1] / 'main.py')
        result = subprocess.run([sys.executable, '-B', script, 'missing-file.png'], capture_output=True,
                                text=True, encoding='utf-8', timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
