# app/browser.py
from playwright.sync_api import sync_playwright, Page, TimeoutError as PWTimeout
from typing import Callable, List
import time
from app.schema import SurveyQuestion, QuestionType, SurveyAnswers

WAIT = 15000

def _text(el):
    try: return el.inner_text(timeout=2000).strip()
    except: return ""

def _query_all(page: Page, sel: str):
    try: return page.locator(sel)
    except: return None

def _detect_questions(page: Page) -> List[SurveyQuestion]:
    qs: List[SurveyQuestion] = []

    # 1) Open text
    for idx, loc in enumerate(page.locator("textarea, input[type='text'], input[type='search']").all()):
        qid = f"text_{idx}"
        label = loc.get_attribute("aria-label") or ""
        prompt = label or _text(loc.locator("xpath=ancestor::*[label][1]/label").first) or "Tell us about your visit"
        qs.append(SurveyQuestion(question_id=qid, prompt=prompt, qtype=QuestionType.OPEN_TEXT))

    # 2) Radio groups (single choice)
    for gidx, grp in enumerate(page.locator("fieldset").all()):
        # radios inside fieldset
        radios = grp.locator("input[type='radio']")
        if radios.count() == 0: continue
        label = _text(grp.locator("legend").first)
        options = []
        for i in range(min(radios.count(), 20)):
            node = radios.nth(i)
            txt = node.get_attribute("value") or _text(node.locator("xpath=following-sibling::*[1]").first)
            options.append(txt or f"option_{i}")
        qid = f"radio_{gidx}"
        qs.append(SurveyQuestion(question_id=qid, prompt=label or "Please select one", qtype=QuestionType.MULTIPLE_CHOICE_SINGLE, options=options))

    # 3) Checkboxes (multi choice)
    for gidx, grp in enumerate(page.locator(":visible").locator("div, fieldset").all()):
        checks = grp.locator("input[type='checkbox']")
        if checks.count() >= 2:
            label = _text(grp.locator("legend, label").first) or "Select all that apply"
            opts = []
            for i in range(min(checks.count(), 20)):
                node = checks.nth(i)
                txt = node.get_attribute("value") or _text(node.locator("xpath=following-sibling::*[1]").first)
                opts.append(txt or f"option_{i}")
            qid = f"check_{gidx}"
            qs.append(SurveyQuestion(question_id=qid, prompt=label, qtype=QuestionType.MULTIPLE_CHOICE_MULTI, options=opts))

    # 4) Selects
    for idx, sel in enumerate(page.locator("select").all()):
        label = _text(sel.locator("xpath=ancestor::*[label][1]/label").first) or sel.get_attribute("aria-label") or "Choose one"
        opts = []
        for i in range(sel.locator("option").count()):
            t = _text(sel.locator("option").nth(i))
            if t: opts.append(t)
        qs.append(SurveyQuestion(question_id=f"select_{idx}", prompt=label, qtype=QuestionType.SELECT, options=opts))

    # 5) Sliders/stars (scale)
    for idx, slider in enumerate(page.locator("input[type='range'], [role='slider'], [aria-label*='star']").all()):
        label = slider.get_attribute("aria-label") or "Rate your experience"
        # We don't always know bounds; LLM can just say "max" and we map to far right
        qs.append(SurveyQuestion(question_id=f"scale_{idx}", prompt=label, qtype=QuestionType.SCALE))

    # 6) Matrix tables (Likert)
    for tidx, table in enumerate(page.locator("table").all()):
        if table.locator("input[type='radio']").count() >= 3:
            # group all radios by row label
            rows = table.locator("tr")
            cols = [ _text(c) for c in rows.nth(0).locator("th, td").all() ][1:]  # skip first label col
            for r in range(1, rows.count()):
                row = rows.nth(r)
                row_label = _text(row.locator("th, td").first) or f"Item {r}"
                qid = f"matrix_{tidx}_{r}"
                qs.append(SurveyQuestion(
                    question_id=qid,
                    prompt=row_label,
                    qtype=QuestionType.MATRIX,
                    options=cols,
                    group=f"matrix_{tidx}"
                ))
    return qs

def _apply_answers(page: Page, questions: List[SurveyQuestion], answers: SurveyAnswers):
    # map generated answers into DOM interactions
    for q in questions:
        ans = answers.answers.get(q.question_id)
        if ans is None: 
            continue
        try:
            if q.qtype == QuestionType.OPEN_TEXT:
                # fill first matching textarea/input
                target = page.locator("textarea, input[type='text'], input[type='search']").first
                target.fill(ans)
            elif q.qtype == QuestionType.MULTIPLE_CHOICE_SINGLE:
                # click matching radio by label/value
                if q.options:
                    # try to click by label text
                    page.get_by_label(ans, exact=False).check(timeout=3000)
                else:
                    page.locator("input[type='radio']").first.check()
            elif q.qtype == QuestionType.MULTIPLE_CHOICE_MULTI:
                if isinstance(ans, str):
                    selected = [x.strip() for x in ans.split("|") if x.strip()]
                else:
                    selected = ans
                for v in selected[:3]:
                    page.get_by_label(v, exact=False).check(timeout=3000)
            elif q.qtype == QuestionType.SELECT:
                page.locator("select").first.select_option(label=ans)
            elif q.qtype == QuestionType.SCALE:
                # try sliders first
                if page.locator("input[type='range']").count():
                    rng = page.locator("input[type='range']").first
                    page.evaluate("(el)=>el.value=el.max||10", rng)
                    rng.dispatch_event("change")
                else:
                    # star widgets: click last star
                    stars = page.locator("[aria-label*='star'], [class*='star']")
                    if stars.count():
                        stars.nth(stars.count()-1).click()
            elif q.qtype == QuestionType.MATRIX:
                # pick column label closest to ans
                page.get_by_role("radio", name=ans, exact=False).check(timeout=3000)
            time.sleep(0.2)
        except Exception:
            continue

def run_survey(
    url: str,
    answers: SurveyAnswers,
    answer_factory: Callable[[List[SurveyQuestion]], SurveyAnswers] | None = None,
) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()

        print(f"Navigating to {url} ...")
        page.goto(url, timeout=60000, wait_until="domcontentloaded")

        # simple captcha gate you already had elsewhere—keep it
        # Optionally: wait for a common survey container
        try:
            page.wait_for_selector("form, button:has-text('Start'), text=/survey/i", timeout=WAIT)
        except PWTimeout:
            print("Survey UI not detected; continuing anyway.")

        # If landing pages require a start button
        for sel in ["text=Start", "text=Begin", "button:has-text('Next')"]:
            try:
                page.locator(sel).first.click(timeout=2000)
                break
            except Exception:
                pass

        questions = _detect_questions(page)
        if answer_factory is not None:
            answers = answer_factory(questions)
        _apply_answers(page, questions, answers)

        for sel in ["button:has-text('Submit')", "text=Submit", "input[type='submit']"]:
            try:
                page.locator(sel).first.click(timeout=2000)
                print("Submitted.")
                break
            except Exception:
                pass

        time.sleep(2)
        browser.close()