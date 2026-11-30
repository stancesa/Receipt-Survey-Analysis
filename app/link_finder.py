# app/link_finder.py
from urllib.parse import urlparse
import re
from typing import List, Tuple

SURVEY_HINTS = [
    "survey", "feedback", "tell", "experience", "opinion", "prize",
    "win", "contest", "sweepstake", "draw", "rateus", "voice",
]
EXCLUDE_HINTS = [
    "privacy", "terms", "contact", "careers", "press", "about",
    "facebook.com", "instagram.com", "twitter.com", "tiktok.com",
    "apps.apple.com", "play.google.com"
]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "ow.ly", "rb.gy", "goo.gl", "lnkd.in"]

def _host(u: str) -> str:
    try: return urlparse(u if u.startswith("http") else "http://" + u).netloc.lower()
    except: return ""

def score_url(u: str) -> int:
    s = 0
    lu = u.lower()
    host = _host(u)

    # base: survey hints
    s += sum(3 for h in SURVEY_HINTS if h in lu)
    # demerits
    s -= sum(2 for h in EXCLUDE_HINTS if h in lu)

    # shorteners: plausible survey links
    if any(host.endswith(dom) for dom in SHORTENERS): s += 2

    # query parameters like ?code=, ?id=
    if re.search(r"[?&](code|id|invite|token)=", lu): s += 1

    # generic homepage penalty
    if re.match(r"^https?://[^/]+/?$", lu): s -= 1

    return s

def pick_best_survey_url(urls: List[str], text: str = "") -> Tuple[str, List[Tuple[str,int]]]:
    lines = text.splitlines()
    scored = []
    for u in urls:
        parsed = urlparse(u)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            continue
        score = score_url(u)
        printed = re.sub(r"^https?://", "", u, flags=re.IGNORECASE).lower()
        for index, line in enumerate(lines):
            if printed in line.lower():
                context = " ".join(lines[max(0, index - 1):index + 2]).lower()
                if any(hint in context for hint in ("survey", "feedback", "tell us", "how we did", "contest")):
                    score += 6
                break
        scored.append((u, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    best = scored[0][0] if scored and scored[0][1] > 0 else ""
    return best, scored