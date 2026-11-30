# app/utils.py
import json, re
from PIL import Image, ImageDraw

EMAIL_RE = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
PHONE_RE = re.compile(r'(?:(?:\+?\d{1,3}[\s-]?)?(?:\(\d{3}\)|\d{3})[\s-]?\d{3}[\s-]?\d{4})')
PAN_RE = re.compile(r'(?<!\d)(?:\d[\s-]*){12,}\d(?!\d)')
ACCT_RE = re.compile(r'(?i)account\s*number\s*[:\-]?\s*\w+')
LOYALTY_RE = re.compile(r'(?i)\b(loyalty|rewards?|member)\s*[:\-]?\s*\w+')

def load_template(store_name):
    try:
        with open("data/survey_templates.json", encoding="utf-8") as f:
            templates = json.load(f)
        return templates.get(store_name.lower(), {})
    except Exception:
        return {}

def load_user_profile():
    with open("data/user_profile.json", encoding="utf-8") as f:
        return json.load(f)

def redact_sensitive_info(text: str) -> str:
    text = PAN_RE.sub('[REDACTED_CREDIT_CARD]', text)
    text = ACCT_RE.sub('[REDACTED_ACCOUNT]', text)
    text = EMAIL_RE.sub('[REDACTED_EMAIL]', text)
    text = PHONE_RE.sub('[REDACTED_PHONE]', text)
    text = LOYALTY_RE.sub('[REDACTED_LOYALTY]', text)
    return text

def redact_image(image_path, regions):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)
    for region in regions:
        draw.rectangle(region, fill="black")
    redacted_path = image_path.rsplit(".", 1)[0] + "_redacted.jpg"
    image.save(redacted_path, quality=92)
    return redacted_path