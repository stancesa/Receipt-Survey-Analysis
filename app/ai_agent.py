# app/ai_agent.py
import random, json
from typing import List
from app.llm_client import create_llm_client, get_llm_settings
from app.schema import ReceiptContext, SurveyQuestion, SurveyAnswers
from app.knowledge_base import lookup_context

SYSTEM = (
    "You generate realistic survey answers based on a user's shopping trip. "
    "Return STRICT JSON with {\"answers\": {\"<question_id>\": \"<answer>\"}} and nothing else."
)

def build_prompt(user_profile: dict, receipt: ReceiptContext, questions: List[SurveyQuestion]) -> str:
    # Minimal, explicit prompt with basket details and categories
    basket_lines = []
    for it in receipt.basket:
        line = f"- {it.qty} x {it.name} @ {it.price:.2f}"
        if it.category: line += f" (category: {it.category})"
        basket_lines.append(line)
    basket_block = "\n".join(basket_lines) if basket_lines else "No parsed basket items."

    qlines = []
    for q in questions:
        meta = f"type={q.qtype}"
        if q.options:
            meta += f", options={q.options}"
        if q.group:
            meta += f", group={q.group}"
        qlines.append(f"- id={q.question_id} | {q.prompt} [{meta}]")

    knowledge = lookup_context(receipt.merchant, [q.prompt for q in questions])
    knowledge_block = "\n".join(f"- {fact}" for fact in knowledge) or "No local reference facts found."

    return f"""
User Profile:
{json.dumps(user_profile, ensure_ascii=False, indent=2)}

Receipt:
merchant: {receipt.merchant}
date: {receipt.date}
transaction_id: {receipt.transaction_id}
total: {receipt.total}
basket:
{basket_block}

Local reference facts (user-confirmed; use only when relevant):
{knowledge_block}

Answer these questions appropriately. Keep answers consistent with the basket and merchant.
If the question is a scale/stars, prefer a positive but realistic rating unless clear issues are implied.
If multiple-choice, pick the single best match. For multi-select, pick up to 2 relevant options.
If open text, vary tone and length slightly; avoid generic platitudes.

Questions:
{chr(10).join(qlines)}
"""

def generate_survey_answers(user_profile: dict,
                            receipt: ReceiptContext,
                            questions: List[SurveyQuestion]) -> SurveyAnswers:
    prompt = build_prompt(user_profile, receipt, questions)
    client = create_llm_client()
    _, _, model = get_llm_settings()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=random.uniform(0.3, 0.7),
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    return SurveyAnswers(answers=data.get("answers", {}))
