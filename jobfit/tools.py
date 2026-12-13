"""The five tools the agent can call, plus the checks used by the evals.

Three tools are plain Python (match_skills, check_salary, log_to_tracker), so
they are tested and never hallucinate. Two use the LLM (extract_job,
draft_cover_note).
"""
import csv
import json
import re
from datetime import date
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from .llm import Usage, chat

ROOT = Path(__file__).resolve().parent.parent
SKILLS_PATH = ROOT / "skills.json"
TRACKER_PATH = ROOT / "tracker.csv"

# Fixed rates to AED. USD, SAR and QAR are pegged; add more if your ads need them.
AED_RATES = {"AED": 1.0, "USD": 3.6725, "SAR": 0.9793, "QAR": 1.0089}
PERIOD_TO_MONTH = {"month": 1.0, "year": 1 / 12, "week": 52 / 12, "day": 22.0, "hour": 22 * 8}

# Skills an LLM might add to a cover note. Any of these that are not in
# skills.json count as unsupported claims.
COMMON_SKILLS = [
    "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn", "langchain", "llamaindex",
    "langgraph", "crewai", "autogen", "hugging face", "transformers", "openai api", "rag",
    "vector database", "pinecone", "faiss", "chromadb", "fine-tuning", "mlops", "airflow",
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform", "linux",
    "power bi", "tableau", "looker", "pandas", "numpy", "spark", "hadoop", "kafka",
    "snowflake", "databricks", "dbt", "mongodb", "redis", "react", "angular", "vue",
    "node.js", "typescript", "django", "flask", "fastapi", "c++", "c#", ".net", "golang",
    "rust", "php", "ruby", "swift", "kotlin", "matlab", "sas", "spss", "n8n",
    "zapier", "make.com", "uipath", "power automate", "salesforce", "sap", "jira",
    "computer vision", "nlp", "deep learning", "statistics", "french", "hindi", "urdu",
]


class JobFields(BaseModel):
    title: str = ""
    company: str = ""
    location: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    currency: Optional[str] = None
    salary_period: Optional[str] = Field(default=None, description="month, year, week, day or hour")
    required_skills: list[str] = Field(default_factory=list)
    years_experience: Optional[float] = None


def load_profile(path: Path = SKILLS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _alias_pattern(alias: str) -> re.Pattern:
    # Letters, digits, '#', '+' and '.' next to the alias mean a different word:
    # "java" must not match "javascript", "c" must not match "c#" or "c++".
    return re.compile(r"(?<![\w#+.])" + re.escape(alias.lower()) + r"(?![\w#+])")


def _matches_any(text: str, aliases: list[str]) -> bool:
    text = text.lower()
    return any(_alias_pattern(a).search(text) for a in aliases)


# ---------- tool 1: extract_job (LLM) ----------

EXTRACT_PROMPT = """Extract these fields from the job ad and return JSON only, with exactly these keys:
title, company, location, salary_min, salary_max, currency, salary_period, required_skills, years_experience.
Rules:
- salary_min / salary_max are numbers, or null if no salary is stated. One figure: put it in both.
- currency is a 3-letter code (AED, USD, ...) or null. salary_period is month, year, week, day, hour or null.
- required_skills is a list of short skill names (tools, languages, methods) the ad asks for. Max 15.
- years_experience is the minimum years asked for, or null if not stated.
- Use "" for unknown text fields. Do not guess values that are not in the ad."""


def extract_job(ad_text: str, client, usage: Usage) -> dict:
    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": f"Job ad:\n\n{ad_text}"},
    ]
    last_error = ""
    for _ in range(2):
        resp = chat(client, usage, messages=messages, response_format={"type": "json_object"})
        raw = resp.choices[0].message.content or ""
        try:
            return JobFields.model_validate(json.loads(raw)).model_dump()
        except (json.JSONDecodeError, ValidationError) as err:
            last_error = str(err)[:300]
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That was not valid. Error: {last_error}. Return valid JSON only."})
    return {"error": f"extraction failed: {last_error}"}


# ---------- tool 2: match_skills (Python) ----------

def match_skills(required_skills: list[str], profile: dict) -> dict:
    matched, missing = [], []
    for req in required_skills:
        hit = next((s["name"] for s in profile["skills"] if _matches_any(req, s["aliases"])), None)
        if hit:
            matched.append({"required": req, "my_skill": hit})
        else:
            missing.append(req)
    total = len(required_skills)
    return {
        "matched": matched,
        "missing": missing,
        "match_score": round(len(matched) / total, 2) if total else 0.0,
    }


# ---------- tool 3: check_salary (Python) ----------

def to_aed_month(amount: Optional[float], currency: Optional[str], period: Optional[str]) -> Optional[float]:
    if amount is None:
        return None
    rate = AED_RATES.get((currency or "AED").upper())
    factor = PERIOD_TO_MONTH.get((period or "month").lower())
    if rate is None or factor is None:
        return None
    return round(amount * rate * factor, 2)


def check_salary(salary_min, salary_max, currency, period, floor: float) -> dict:
    top = salary_max if salary_max is not None else salary_min
    if top is None:
        return {"status": "not_listed", "aed_month_max": None, "floor": floor}
    if (currency or "AED").upper() not in AED_RATES or (period or "month").lower() not in PERIOD_TO_MONTH:
        return {"status": "unknown_currency_or_period", "aed_month_max": None, "floor": floor}
    aed = to_aed_month(top, currency, period)
    return {"status": "ok" if aed >= floor else "below_floor", "aed_month_max": aed, "floor": floor}


# ---------- tool 4: draft_cover_note (LLM) ----------

NOTE_PROMPT = """Write a cover note of at most 120 words for {name} applying to "{title}" at {company}.
Use ONLY these skills and evidence. Do not mention any other skill, tool, language or experience.
Skills that match this job: {matched}
Evidence: {evidence}
Projects (mention both, JobFit Agent first, one sentence each): {projects}
Education: {education}
Tone: between formal and casual. No phone number. No placeholders. Plain text only."""


def _profile_text(profile: dict) -> str:
    """Everything the profile says about the candidate, for checking claims against."""
    parts = list(profile.get("evidence", {}).values()) + list(profile.get("projects", []))
    parts += [profile.get("education", "")]
    return " ".join(parts).lower()


def find_unsupported_claims(note: str, profile: dict, missing_skills: list[str]) -> list[str]:
    """Skill words in the note that nothing in skills.json backs up.

    A word counts as backed up if it is one of the listed skills, or if it appears in
    the evidence or projects text (e.g. "AI agent" is backed by the JobFit Agent project).
    """
    mine = [a for s in profile["skills"] for a in s["aliases"]]
    backed_text = _profile_text(profile)
    candidates = set(COMMON_SKILLS) | {m.lower().strip() for m in missing_skills if m.strip()}
    found = []
    for term in sorted(candidates):
        if not _matches_any(note, [term]):
            continue
        singular = term[:-1] if term.endswith("s") else term
        if _matches_any(term, mine) or _matches_any(backed_text, [term]) or _matches_any(backed_text, [singular]):
            continue
        found.append(term)
    return found


def draft_cover_note(job: dict, match: dict, profile: dict, client, usage: Usage) -> dict:
    matched_names = sorted({m["my_skill"] for m in match["matched"]})
    if not matched_names:
        # No direct match (e.g. a --note on a Skip): fall back to the skills with real evidence.
        matched_names = sorted(profile.get("evidence", {}))
    evidence = {k: v for k, v in profile.get("evidence", {}).items() if k in matched_names} or profile.get("evidence", {})
    prompt = NOTE_PROMPT.format(
        name=profile["candidate"],
        title=job.get("title") or "this role",
        company=job.get("company") or "your company",
        matched=", ".join(matched_names) or "none",
        evidence=json.dumps(evidence),
        projects=json.dumps(profile.get("projects", [])),
        education=profile.get("education", ""),
    )
    note = ""
    max_tokens = 4000  # gpt-oss "thinks" before writing, so leave plenty of room
    for _ in range(3):
        resp = chat(client, usage, messages=[{"role": "user", "content": prompt}], max_completion_tokens=max_tokens)
        choice = resp.choices[0]
        note = (choice.message.content or "").strip()
        if getattr(choice, "finish_reason", None) == "length":
            max_tokens *= 2  # cut off mid-way: try again with more room
            continue
        if note:
            break
    return {"note": note, "unsupported_claims": find_unsupported_claims(note, profile, match["missing"])}


# ---------- tool 5: log_to_tracker (Python) ----------

TRACKER_COLUMNS = ["date", "title", "company", "location", "salary_aed_month_max", "match_score", "verdict", "reason"]


def log_to_tracker(row: dict, path: Path = TRACKER_PATH, dry_run: bool = False) -> dict:
    row = {"date": date.today().isoformat(), **row}
    row = {k: row.get(k, "") for k in TRACKER_COLUMNS}
    if not dry_run:
        path = Path(path)
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TRACKER_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
    return {"logged": not dry_run, "row": row}
