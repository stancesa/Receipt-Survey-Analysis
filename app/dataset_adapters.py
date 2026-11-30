"""Convert SROIE and CORD annotations into the local evaluation format."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.receipt_pipeline import redact_ocr_text


def _money(value: Any) -> str:
    text = re.sub(r"[^\d,.\-]", "", str(value))
    if not text:
        raise ValueError("Dataset money value has no digits")
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", text):
        text = text.replace(",", "").replace(".", "")
    elif re.fullmatch(r"-?\d+(?:[.,]\d{1,2})?", text):
        text = text.replace(",", ".")
    else:
        raise ValueError("Ambiguous dataset money format")
    return str(Decimal(text))


def sroie_annotation(image: str, boxes_text: str, fields: dict[str, Any]) -> dict[str, Any]:
    lines: list[str] = []
    for row in boxes_text.splitlines():
        if not row.strip():
            continue
        columns = row.split(",", 8)
        if len(columns) != 9:
            raise ValueError("SROIE text rows must have eight coordinates and text")
        for coordinate in columns[:8]:
            int(coordinate)
        lines.append(columns[8])
    output_fields: dict[str, str] = {}
    for source, target in (("company", "merchant_name"), ("address", "merchant_address")):
        if fields.get(source):
            output_fields[target] = redact_ocr_text(str(fields[source]))
    if fields.get("total"):
        output_fields["total"] = _money(fields["total"])
    if fields.get("date"):
        value = str(fields["date"]).strip()
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
            try:
                output_fields["date"] = datetime.strptime(value, fmt).date().isoformat()
                break
            except ValueError:
                continue
        else:
            raise ValueError("Unsupported SROIE date format")
    return {"schema_version": 1, "image": image, "ocr_text": redact_ocr_text("\n".join(lines)),
            "fields": output_fields}


def cord_annotation(image: str, data: dict[str, Any]) -> dict[str, Any]:
    lines = [" ".join(str(word["text"]) for word in line["words"])
             for line in data["valid_line"]]
    ground_truth = data.get("gt_parse", {})
    if not isinstance(ground_truth, dict):
        raise ValueError("CORD gt_parse must be an object")
    fields: dict[str, str] = {}
    total = ground_truth.get("total", {})
    if isinstance(total, dict) and total.get("total_price"):
        fields["total"] = _money(total["total_price"])
    annotation: dict[str, Any] = {
        "schema_version": 1, "image": image,
        "ocr_text": redact_ocr_text("\n".join(lines)), "fields": fields,
    }
    if "menu" in ground_truth:
        if not isinstance(ground_truth["menu"], list):
            raise ValueError("CORD menu must be a list")
        items = []
        for item in ground_truth["menu"]:
            if not isinstance(item, dict):
                raise ValueError("CORD menu entries must be objects")
            description = item.get("nm")
            amount = item.get("price")
            items.append({
                "description": redact_ocr_text(str(description)) if description is not None else None,
                "amount": _money(amount) if amount is not None else None,
            })
        annotation["items"] = items
    return annotation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("sroie", "cord"))
    parser.add_argument("--image", required=True, help="Image path relative to the output label")
    parser.add_argument("--annotation", type=Path, required=True, help="Dataset JSON annotation")
    parser.add_argument("--boxes", type=Path, help="SROIE transcription file")
    parser.add_argument("--output", type=Path, required=True, help="New local label file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output file already exists")
    if redact_ocr_text(args.image) != args.image:
        parser.error("Image path contains potentially sensitive text")
    if args.dataset == "sroie" and not args.boxes:
        parser.error("SROIE requires --boxes")
    data = json.loads(args.annotation.read_text(encoding="utf-8-sig"))
    if args.dataset == "sroie":
        annotation = sroie_annotation(args.image, args.boxes.read_text(encoding="utf-8-sig"), data)
    else:
        annotation = cord_annotation(args.image, data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(annotation, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
