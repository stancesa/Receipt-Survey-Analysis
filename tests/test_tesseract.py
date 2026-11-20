# test_tesseract.py
import pytesseract
from PIL import Image, ImageDraw, ImageFont

# If tesseract isn't on PATH, uncomment and set the path:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Make a tiny test image with known text
img = Image.new("RGB", (600, 120), "white")
d = ImageDraw.Draw(img)
d.text((10, 40), "Store: Metro  #123  Total 12.99", fill="black")
img.save("test_receipt.png")

print("Tesseract version:", pytesseract.get_tesseract_version())
print("OCR:", pytesseract.image_to_string(Image.open("test_receipt.png")))