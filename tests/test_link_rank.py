# test_link_rank.py
from app.link_finder import pick_best_survey_url

urls = [
  "https://example.com",
  "https://brand.com/privacy",
  "https://tell.brand.com/feedback?code=12345",
  "https://bit.ly/xyz"
]
best, scored = pick_best_survey_url(urls)
print("Best:", best)
print("Top scored:", scored)