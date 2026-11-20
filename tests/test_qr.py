# test_qr.py
import qrcode, cv2
from app.ocr import decode_qr_codes

url = "storeopinion.ca"
img = qrcode.make(url)
img.save("qr.png")

bgr = cv2.imread("qr.png")
print("Decoded:", decode_qr_codes(bgr))