import tempfile
import unittest
from pathlib import Path

import cv2
import qrcode

from app.ocr import decode_qr_codes


class TestQrDecoding(unittest.TestCase):
    def test_decodes_generated_qr_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "survey.png"
            qrcode.make("storeopinion.ca").save(path)
            decoded = decode_qr_codes(cv2.imread(str(path)))
        self.assertIn("storeopinion.ca", decoded)
