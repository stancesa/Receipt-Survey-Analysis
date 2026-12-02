import cv2
import numpy as np
import qrcode

from app.ocr import decode_qr_codes


def test_qr_decodes_receipt_url():
    url = "https://storeopinion.ca"
    image = qrcode.make(url).convert("RGB")
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    assert url in decode_qr_codes(bgr)
