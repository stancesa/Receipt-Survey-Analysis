"""Optional multimodal receipt extraction for OpenAI-compatible vision models."""

import base64
import io
import json
import math
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from app.llm_client import create_llm_client, get_llm_settings
from app.ocr import extract_text_urls
from app.receipt_parser import categorize
from app.schema import BasketItem, ReceiptContext
from app.utils import redact_sensitive_info


def _receipt_image(image_path: str, *, focus_receipt: bool = False):
    from PIL import Image, ImageOps

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if focus_receipt:
        import cv2
        import numpy as np

        from app.preprocess import crop_to_receipt_border, resize_to_width

        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        crop, quad = crop_to_receipt_border(resize_to_width(bgr, target_w=1600))
        if quad is not None:
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return image


def _encode_image(image, *, quality: int = 90) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _image_data_url(image_path: str, *, focus_receipt: bool = False) -> str:
    image = _receipt_image(image_path, focus_receipt=focus_receipt)
    limit = 1200 if focus_receipt else 2048
    image.thumbnail((limit, limit))
    return _encode_image(image)


@dataclass(frozen=True)
class VisionTile:
    top: int
    bottom: int
    items: list[BasketItem]


@dataclass(frozen=True)
class VisionDetails:
    tiles: list[VisionTile]
    survey_urls: list[str]
    warnings: list[str]


def _review_url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    urls = extract_text_urls(text)
    if len(urls) != 1:
        return None
    url = urls[0]
    if text != url and "https://" + text != url:
        return None
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.password or redact_sensitive_info(url) != url):
        return None
    return url


def require_local_ollama() -> None:
    _, base_url, _ = get_llm_settings(default_model="qwen2.5vl:3b")
    endpoint = urlsplit(base_url or "")
    if (endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1")
            or endpoint.port != 11434 or endpoint.username or endpoint.password):
        raise ValueError("Local vision requires local Ollama on port 11434")


def _tile_bounds(width: int, height: int, *, overlap: bool) -> list[tuple[int, int]]:
    tile_height = max(1, round(1.25 * width))
    step = max(1, round(tile_height * 0.75)) if overlap else tile_height
    bounds = []
    for top in range(0, height, step):
        bottom = min(height, top + tile_height)
        bounds.append((top, bottom))
        if len(bounds) > 12:
            raise ValueError("Local vision requires more than 12 image tiles; use closer images")
        if bottom == height:
            break
    return bounds


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def transcribe_receipt_image(image_path: str) -> str:
    """Transcribe local image tiles with Ollama; returned text is unverified and redacted."""
    from PIL import Image

    require_local_ollama()
    _, base_url, model = get_llm_settings(default_model="qwen2.5vl:3b")
    endpoint = urlsplit(base_url or "")
    url = urlunsplit((endpoint.scheme, endpoint.netloc, "/api/generate", "", ""))
    image = _receipt_image(image_path, focus_receipt=True)
    width, height = image.size
    bounds = _tile_bounds(width, height, overlap=False)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    parts = []
    for index, (top, bottom) in enumerate(bounds):
        tile = image.crop((0, top, width, bottom))
        tile = tile.resize((800, max(1, round(tile.height * 800 / width))), Image.Resampling.LANCZOS)
        image_data = _encode_image(tile, quality=95).split(",", 1)[1]
        body = {
            "model": model,
            "prompt": ("Transcribe the visible receipt text exactly as printed, line by line. "
                       "Do not guess missing or unreadable text. Return only the visible transcription, "
                       "no descriptions."),
            "images": [image_data],
            "stream": False,
            "keep_alive": 0 if index == len(bounds) - 1 else "1m",
            "options": {"num_gpu": 0, "num_thread": 4, "num_ctx": 2048,
                        "num_predict": 384, "temperature": 0},
        }
        request = Request(url, data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=180) as response:
            data = json.load(response)
        if not isinstance(data, dict) or data.get("done") is not True:
            raise ValueError("Local vision returned an invalid or incomplete transcription response")
        if data.get("done_reason") != "stop":
            raise ValueError("Local vision transcription was truncated or did not finish normally")
        text = data.get("response")
        if not isinstance(text, str):
            raise ValueError("Local vision returned an invalid transcription")
        parts.append(text)
    result = redact_sensitive_info("\n".join(parts))
    if not result.strip():
        raise ValueError("Local vision returned an empty transcription")
    return result


def extract_receipt_details(image_path: str) -> VisionDetails:
    """Read overlapping receipt sections using an explicitly local Ollama model."""
    from PIL import Image

    require_local_ollama()
    _, _, model = get_llm_settings(default_model="qwen2.5vl:3b")
    image = _receipt_image(image_path, focus_receipt=True)
    width, height = image.size
    bounds = _tile_bounds(width, height, overlap=True)

    client = create_llm_client()
    tiles: list[VisionTile] = []
    urls: list[str] = []
    warnings: list[str] = []
    prompt = (
        "Read this portion of a receipt. Return JSON with keys items and survey_url. "
        "Items is an array of purchased products visible in this portion, each with name and price. "
        "Name is the printed product description only: omit product codes and standalone tax or "
        "classification flags. Exclude totals, payments, promotions and blank or unreadable lines. "
        "survey_url must be the exact website visibly printed for customer feedback or a survey; "
        "null if missing or unreadable. Never guess or use outside knowledge. "
        'Always include both keys, even when nothing is visible: {"items": [], "survey_url": null}.'
    )
    for top, bottom in bounds:
        tile = image.crop((0, top, width, bottom))
        tile = tile.resize((800, max(1, round(tile.height * 800 / width))), Image.Resampling.LANCZOS)
        response = client.chat.completions.create(
            model=model, temperature=0, response_format={"type": "json_object"},
            extra_body={"think": False},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _encode_image(tile, quality=95)}},
            ]}],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Detailed vision returned an empty response")
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("Detailed vision returned an invalid response")
        if "items" not in data or "survey_url" not in data:
            warnings.append("Detailed vision returned incomplete tile responses; results may be incomplete.")
        raw_items = data.get("items", [])
        if not isinstance(raw_items, list):
            raise ValueError("Detailed vision returned an invalid item list")
        items: list[BasketItem] = []
        for item in raw_items:
            if not isinstance(item, dict):
                raise ValueError("Detailed vision returned an invalid item")
            name, price = item.get("name"), item.get("price")
            if name is None or price is None:
                warnings.append("Detailed vision omitted an item with an unreadable name or price.")
                continue
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Detailed vision returned an invalid item name")
            name = name.strip()
            if redact_sensitive_info(name) != name:
                warnings.append("Detailed vision withheld an item containing potentially sensitive text.")
                continue
            if isinstance(price, bool):
                raise ValueError("Detailed vision returned an invalid item price")
            try:
                amount = float(price)
            except (TypeError, ValueError) as exc:
                raise ValueError("Detailed vision returned an invalid item price") from exc
            if not math.isfinite(amount) or amount < 0:
                raise ValueError("Detailed vision returned an invalid item price")
            items.append(BasketItem(name=name, qty=1.0, price=amount, category=categorize(name)))
        tiles.append(VisionTile(top, bottom, items))
        raw_url = data.get("survey_url")
        if raw_url is not None:
            url = _review_url(raw_url)
            if url is None:
                warnings.append("Detailed vision returned an invalid or sensitive survey URL; it was withheld.")
            elif url not in urls:
                urls.append(url)
    return VisionDetails(tiles, urls, list(dict.fromkeys(warnings)))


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
    is_ollama = bool(base_url and urlparse(base_url).port == 11434)
    if is_ollama:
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
                    "A payment reference, authorization number, card number, or survey code "
                    "is not a transaction ID. "
                    "Each basket item has name, qty, price, and category."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"OCR text:\n{ocr_text[:3000 if is_ollama else 12000]}"},
                    {"type": "image_url", "image_url": {
                        "url": _image_data_url(image_path, focus_receipt=is_ollama)
                    }},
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
        if field == "transaction_id":
            if ocr_value != vision_value:
                warnings.append(
                    "Vision transaction ID was not confirmed by a matching labeled OCR value; "
                    "check the original receipt."
                )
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