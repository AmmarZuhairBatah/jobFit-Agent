"""Compare one Result with one hand-made label row."""
import difflib
import re

LOCATION_ALIASES = {"al ayn": "al ain", "alain": "al ain", "abudhabi": "abu dhabi"}


def _words(text) -> str:
    text = str(text or "").lower().replace("&", " and ")
    text = re.sub(r"\(.*?\)", " ", text)  # drop "(Node.js & AI Integration)" style extras
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text).split())


def title_ok(pred, label) -> bool:
    p, l = _words(pred), _words(label)
    if not (p and l):
        return False
    if p == l or l in p or p in l:
        return True
    return difflib.SequenceMatcher(None, p, l).ratio() >= 0.85  # forgives small typos


def location_ok(pred, label) -> bool:
    city = _words(str(label).split(",")[0])
    pred_words = _words(pred)
    city = LOCATION_ALIASES.get(city, city)
    for alias, real in LOCATION_ALIASES.items():
        pred_words = pred_words.replace(alias, real)
    return bool(city) and city in pred_words


def salary_ok(pred_aed, label_aed) -> bool:
    label_blank = str(label_aed).strip() == ""
    if pred_aed in (None, ""):
        return label_blank
    if label_blank:
        return False
    label_value = float(label_aed)
    return abs(float(pred_aed) - label_value) <= 0.02 * label_value


def decision_ok(pred, label) -> bool:
    return str(pred or "").strip().lower() == str(label or "").strip().lower()


def score(result, label: dict) -> dict:
    claim_free = None
    if result.note:
        claim_free = len(result.unsupported_claims) == 0
    return {
        "title_ok": title_ok(result.job.get("title"), label.get("title")),
        "location_ok": location_ok(result.job.get("location"), label.get("location")),
        "salary_ok": salary_ok(result.salary.get("aed_month_max"), label.get("salary_aed_month", "")),
        "decision_ok": decision_ok(result.verdict, label.get("decision")),
        "claim_free": claim_free,
    }
