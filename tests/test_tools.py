from jobfit import tools

PROFILE = tools.load_profile()


def test_java_does_not_match_javascript_and_c_not_csharp():
    out = tools.match_skills(["JavaScript", "C#", "C++", "Java"], PROFILE)
    names = {m["required"]: m["my_skill"] for m in out["matched"]}
    assert names["JavaScript"] == "JavaScript"
    assert names["Java"] == "Java"
    assert "C#" in out["missing"] and "C++" in out["missing"]


def test_sql_aliases_and_score():
    out = tools.match_skills(["PostgreSQL", "Python 3", "Kubernetes", "AWS"], PROFILE)
    assert out["match_score"] == 0.5
    assert out["missing"] == ["Kubernetes", "AWS"]


def test_empty_skills():
    assert tools.match_skills([], PROFILE)["match_score"] == 0.0


def test_salary_ok_below_and_missing():
    assert tools.check_salary(7000, 9000, "AED", "month", 5000)["status"] == "ok"
    assert tools.check_salary(3500, None, "AED", "month", 5000)["status"] == "below_floor"
    assert tools.check_salary(None, None, None, None, 5000)["status"] == "not_listed"


def test_salary_conversion_usd_per_year():
    out = tools.check_salary(None, 24000, "USD", "year", 5000)
    assert out["aed_month_max"] == 7345.0 and out["status"] == "ok"


def test_unknown_currency():
    assert tools.check_salary(5000, 6000, "XYZ", "month", 5000)["status"] == "unknown_currency_or_period"


def test_unsupported_claims():
    note = "I have strong Python and SQL skills and have used PyTorch and AWS."
    assert tools.find_unsupported_claims(note, PROFILE, ["Kubernetes"]) == ["aws", "pytorch"]
    assert tools.find_unsupported_claims("I know Python and Excel.", PROFILE, []) == []


def test_log_to_tracker_writes_header_once(tmp_path):
    path = tmp_path / "tracker.csv"
    tools.log_to_tracker({"title": "A", "verdict": "Apply"}, path)
    tools.log_to_tracker({"title": "B", "verdict": "Skip"}, path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("date,title") and len(lines) == 3


def test_log_to_tracker_dry_run(tmp_path):
    path = tmp_path / "tracker.csv"
    out = tools.log_to_tracker({"title": "A"}, path, dry_run=True)
    assert out["logged"] is False and not path.exists()


def test_claims_backed_by_projects_are_not_flagged():
    note = "I built JobFit Agent, an AI agent that screens job ads, and I use Python."
    assert tools.find_unsupported_claims(note, PROFILE, ["AI agents", "AI", "Ads", "Shopify"]) == []
    assert tools.find_unsupported_claims("I have Shopify experience.", PROFILE, ["Shopify"]) == ["shopify"]
