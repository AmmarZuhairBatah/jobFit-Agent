"""Compare one Result with one hand-made label row."""
import re



def _words(text) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower()).split())


def title_ok(pred, label) -> bool:
    p, l = _words(pred), _words(label)
    return bool(p and l) and (p == l or l in p or p in l)


def location_ok(pred, label) -> bool:
    city = _words(str(label).split(",")[0])
    return bool(city) and city in _words(pred)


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
