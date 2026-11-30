# app/receipt_parser.py
import re
from typing import List
from app.schema import BasketItem

LINE_RE = re.compile(r"^\s*([A-Za-z0-9\-\s&',./]+?)\s+\$?([0-9]+\.[0-9]{2})\s*[A-Za-z]?\s*$")
SUMMARY_RE = re.compile(
    r"(?i)^\s*(?:sub\s*total|total|tax|hst|gst|pst|qst|balance|"
    r"credit|debit|cash|change|tender|payment|amount|points)\b"
)

CATEGORIES = [
    ("meat", ["beef","chicken","pork","steak","lamb","turkey","rib","sausage","ground"]),
    ("seafood", ["salmon","tuna","shrimp","prawn","cod","tilapia","trout","mackerel","squid","scallop"]),
    ("produce", ["apple","banana","lettuce","spinach","kale","tomato","onion","garlic","pepper","cucumber","avocado","berry"]),
    ("bakery", ["bread","baguette","bun","croissant","muffin","cake","cookie","donut","pastry","bagel","tortilla"]),
    ("deli", ["ham","turkey breast","mortadella","bologna","salami","prosciutto","roast beef"]),
    ("dairy", ["milk","cheese","butter","yogurt","cream","mozzarella","cheddar","feta"]),
    ("frozen", ["frozen","ice cream","pizza","fries","nuggets","dumpling"]),
    ("snacks", ["chips", "crisps", "crisp", "popcorn", "pretzel"]),
]

def categorize(name: str) -> str:
    n = name.lower()
    for cat, keys in CATEGORIES:
        if any(k in n for k in keys):
            return cat
    return "other"

def parse_basket(raw_text: str) -> List[BasketItem]:
    items = []
    for line in raw_text.splitlines():
        if re.match(r"(?i)^\s*(?:sub\s*total|total)\b", line):
            break
        if SUMMARY_RE.match(line):
            continue
        m = LINE_RE.match(line)
        if not m: 
            continue
        name = re.sub(r"^\d{6,}\s+", "", m.group(1)).strip()
        if not re.search(r"[A-Za-z]{2}", name):
            continue
        price = float(m.group(2))
        items.append(BasketItem(name=name, qty=1.0, price=price, category=categorize(name)))
    return items