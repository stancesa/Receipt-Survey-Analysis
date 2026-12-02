from app.link_finder import pick_best_survey_url


def test_survey_link_ranks_above_homepage_and_privacy():
    survey = "https://tell.brand.com/feedback?code=12345"
    best, scored = pick_best_survey_url([
        "https://example.com", "https://brand.com/privacy", survey, "https://bit.ly/xyz",
    ])
    assert best == survey
    assert scored[0][1] > scored[-1][1]
