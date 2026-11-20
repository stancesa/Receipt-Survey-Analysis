# app/schema.py
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional

class QuestionType(str, Enum):
    OPEN_TEXT = "open_text"
    MULTIPLE_CHOICE_SINGLE = "multiple_choice_single"
    MULTIPLE_CHOICE_MULTI = "multiple_choice_multi"
    SELECT = "select"
    SCALE = "scale"          # sliders, Likert, stars
    MATRIX = "matrix"

@dataclass
class BasketItem:
    name: str
    qty: float
    price: float
    category: Optional[str] = None

@dataclass
class ReceiptContext:
    merchant: Optional[str]
    date: Optional[str]
    transaction_id: Optional[str]
    total: Optional[float]
    basket: List[BasketItem] = field(default_factory=list)

@dataclass
class SurveyQuestion:
    question_id: str
    prompt: str
    qtype: QuestionType
    options: Optional[List[str]] = None      # for choice/select/scale labels
    group: Optional[str] = None              # matrix group if applicable

@dataclass
class SurveyAnswers:
    answers: Dict[str, str]  # question_id -> chosen value (stringified)