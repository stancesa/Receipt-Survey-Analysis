"""Optional multimodal receipt extraction for OpenAI-compatible vision models."""

import base64
import io
import json
from typing import Any
from urllib.parse import urlparse

from app.llm_client import create_llm_client, get_llm_settings
from app.schema import BasketItem, ReceiptContext


def _image_data_url(image_path: str) -> str:
    from PIL import Image, ImageOps

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2048, 2048))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _to_receipt_context(data: dict[str, Any]) -> ReceiptContext:
    basket = []
    for item in data.get("basket", []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        try:
            basket.append(BasketItem(
                name=str(item["name"]).strip(),
                qty=float(item.get("qty", 1)),
                price=float(item["price"]),
                category=str(item["category"]).strip() if item.get("category") else None,
            ))
        except (TypeError, ValueError, KeyError):
            continue

    total = data.get("total")
    try:
        total = float(total) if total is not None else None
    except (TypeError, ValueError):
        total = None

    def optional_text(key: str) -> str | None:
        value = data.get(key)
        return str(value).strip() if value is not None and str(value).strip() else None

    return ReceiptContext(
        merchant=optional_text("merchant"),
        date=optional_text("date"),
        transaction_id=optional_text("transaction_id"),
        total=total,
        basket=basket,
    )


def extract_receipt_from_image(image_path: str, ocr_text: str) -> ReceiptContext:
    """Use image evidence and OCR text to extract structured receipt data."""
    client = create_llm_client()
    _, base_url, model = get_llm_settings(default_model="qwen2.5vl:3b")
    request_options = {}
    if base_url and urlparse(base_url).port == 11434:
        request_options["extra_body"] = {"think": False}
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        **request_options,
        messages=[
            {
                "role": "system",
                "content": (
                    "Read the receipt image and extract only information visible on it. "
                    "Use the OCR text as a hint, not as ground truth. Do not infer missing values. "
                    "Return JSON with merchant, date, transaction_id, total, and basket; "
                    "use null for unknown scalar values and [] for an unreadable basket. "
                    "Each basket item has name, qty, price, and category."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"OCR text:\n{ocr_text[:12000]}"},
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                ],
            },
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The vision model returned an empty response.")
    return _to_receipt_context(json.loads(content))


def merge_receipt_context(
    ocr_context: ReceiptContext,
    ocr_basket: list[BasketItem],
    vision_context: ReceiptContext,
) -> tuple[ReceiptContext, list[BasketItem], list[str]]:
    """Prefer nonempty vision results, fall back to OCR, and report disagreements."""
    warnings = []
    for field in ("merchant", "date", "transaction_id", "total"):
        ocr_value = getattr(ocr_context, field)
        vision_value = getattr(vision_context, field)
        if vision_value is None:
            continue
        if ocr_value is not None and ocr_value != vision_value:
            warnings.append(f"OCR and vision disagree on {field}; used the vision value.")
        setattr(ocr_context, field, vision_value)

    if vision_context.basket:
        basket = vision_context.basket
        if ocr_basket and ocr_basket != vision_context.basket:
            warnings.append("OCR and vision disagree on basket; used the vision items.")
    else:
        basket = ocr_basket
    ocr_context.basket = basket
    return ocr_context, basket, warnings