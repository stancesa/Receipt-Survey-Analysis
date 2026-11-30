"""Versioned wire models for the local receipt extraction pipeline.

These models define the output contract; they do not themselves perform OCR,
privacy redaction, evidence verification, or confidence calibration.
"""
from __future__ import annotations

from datetime import date as Date, time as Time
from decimal import Decimal
from typing import Annotated, Literal

import pycountry
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
DurationMs = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point(ContractModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


Quad = tuple[Point, Point, Point, Point]
Locations = dict[str, list[Quad]]


class Provenance(ContractModel):
    sources: list[str] = Field(default_factory=list)
    agreement: Literal["agree", "disagree", "single_source", "unknown"] = "unknown"
    token_ids: list[str] = Field(default_factory=list)
    grounded: bool = False


class ValidationCheck(ContractModel):
    name: str
    status: Literal["pass", "fail", "not_applicable", "insufficient_evidence"]
    details: str | None = None


class DecimalModel(ContractModel):
    @field_validator("*", mode="before")
    @classmethod
    def reject_binary_floats(cls, value: object, info: ValidationInfo) -> object:
        # Money and quantities must enter as decimal strings, integers or Decimal.
        assert info.field_name is not None
        field = cls.model_fields[info.field_name]
        if field.annotation in (Decimal, Decimal | None) and isinstance(value, float):
            raise ValueError("Decimal values must not be supplied as floats")
        return value


class Tax(DecimalModel):
    type: Literal["GST", "HST", "PST", "QST", "VAT", "sales_tax"]
    rate: Decimal | None = None
    amount: Decimal | None = None
    reg_no: str | None = None


class Discount(DecimalModel):
    description: str | None = None
    amount: Decimal | None = None
    source_locations: Locations = Field(default_factory=dict)


class Item(DecimalModel):
    amount: Decimal | None = None
    description: str | None = None
    flags: str | None = None
    qty: Decimal | None = None
    remarks: str | None = None
    unitPrice: Decimal | None = None
    modifiers: list[str] = Field(default_factory=list)
    weight: Decimal | None = None
    weight_unit: str | None = None
    unit_price_unit: str | None = None
    discounts: list[Discount] = Field(default_factory=list)
    source_locations: Locations = Field(default_factory=dict)
    field_confidence: dict[str, Probability] = Field(default_factory=dict)
    field_provenance: dict[str, Provenance] = Field(default_factory=dict)


class Receipt(DecimalModel):
    merchant_name: str | None = None
    merchant_address: str | None = None
    merchant_phone: str | None = None
    merchant_website: str | None = None
    merchant_tax_reg_no: str | None = None
    merchant_company_reg_no: str | None = None
    region: str | None = None
    mall: str | None = None
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    receipt_no: str | None = None
    date: Date | None = None
    time: Time | None = None
    items: list[Item] = Field(default_factory=list)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    total: Decimal | None = None
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    service_charge: Decimal | None = None
    tip: Decimal | None = None
    payment_method: str | None = None
    payment_details: str | None = None
    credit_card_type: str | None = None
    credit_card_number: str | None = None
    ocr_text: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    avg_char_width: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    avg_line_height: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    source_locations: Locations = Field(default_factory=dict)
    field_confidence: dict[str, Probability] = Field(default_factory=dict)
    field_provenance: dict[str, Provenance] = Field(default_factory=dict)
    validation: list[ValidationCheck] = Field(default_factory=list)
    needs_review: bool = True
    review_reasons: list[str] = Field(default_factory=list)
    taxes: list[Tax] = Field(default_factory=list)
    discounts: list[Discount] = Field(default_factory=list)
    page_index: int = Field(default=0, ge=0)

    @field_validator("country")
    @classmethod
    def valid_country(cls, value: str | None) -> str | None:
        if value is not None and pycountry.countries.get(alpha_2=value) is None:
            raise ValueError("country must be an ISO 3166-1 alpha-2 code")
        return value

    @field_validator("currency")
    @classmethod
    def valid_currency(cls, value: str | None) -> str | None:
        if value is not None and pycountry.currencies.get(alpha_3=value) is None:
            raise ValueError("currency must be an ISO 4217 currency code")
        return value


class ReceiptResponse(ContractModel):
    ocr_type: Literal["receipts"] = "receipts"
    request_id: str
    ref_no: str | None = None
    file_name: str
    request_received_on: int = Field(ge=0)
    success: bool
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    image_rotation: float | None = Field(default=None, allow_inf_nan=False)
    recognition_completed_on: int | None = Field(default=None, ge=0)
    receipts: list[Receipt] = Field(default_factory=list)
    pipeline_version: str
    engine_versions: dict[str, str] = Field(default_factory=dict)
    processing_time_ms: dict[str, DurationMs] = Field(default_factory=dict)
