"""Baseline: the same job done in ONE prompt, with no tools.

Salary conversion and the unsupported-claims check use the same Python code as
the agent, so the comparison is about the LLM's work only.
"""
import json
import time
from typing import Optional

from . import tools
from .agent import Result
from .llm import DailyLimitReached, Usage, chat

BASELINE_PROMPT = """You screen one job ad for {name}, a 2026 computer science graduate.
Candidate skills: {skills}
Evidence: {evidence}
Education: {education}
Salary floor: {floor} AED per month.

Return JSON only, with exactly these keys:
title, company, location, salary_min, salary_max, currency, salary_period, required_skills, years_experience,
verdict, reason, cover_note.

Field rules: salary_min / salary_max are numbers or null; currency is a 3-letter code or null; salary_period is
month, year, week, day, hour or null; required_skills is a list of short skill names (max 15); years_experience is
the minimum years asked for, or null.

Verdict rules: "Apply" only if ALL are true: the job is in {locations} or fully remote (on-site anywhere else
means Skip); it is a technical, AI, automation or software role, not a {avoid} role; years_experience is
{max_years} or less, or not stated; the salary converted to AED per month is at or above the floor, or no salary is
stated. The share of matching skills does NOT decide the verdict. Otherwise "Skip". reason is one sentence.

cover_note: if Apply, at most 120 words using ONLY the candidate skills and evidence above, tone between formal and
casual, no phone number. If Skip, use ""."""


def run_baseline(ad_text: str, client, profile: Optional[dict] = None) -> Result:
    profile = profile or tools.load_profile()
    usage = Usage()
    result = Result(system="baseline")
    prompt = BASELINE_PROMPT.format(
        name=profile["candidate"],
        skills=", ".join(s["name"] for s in profile["skills"]),
        evidence=json.dumps(profile.get("evidence", {})),
        education=profile.get("education", ""),
        floor=profile["min_salary_aed_month"],
        locations=" or ".join(profile.get("preferences", {}).get("ok_locations", ["Dubai"])),
        avoid=" / ".join(profile.get("preferences", {}).get("avoid_role_types", ["sales"])),
        max_years=profile.get("preferences", {}).get("max_min_years_experience", 4),
    )
    start = time.perf_counter()
    try:
        resp = chat(client, usage, messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Job ad:\n\n{ad_text}"},
        ], response_format={"type": "json_object"})
        data = json.loads(resp.choices[0].message.content or "{}")
        job = tools.JobFields.model_validate({k: data.get(k) for k in tools.JobFields.model_fields if data.get(k) is not None}).model_dump()
        result.job = job
        result.match = tools.match_skills(job["required_skills"], profile)
        result.salary = tools.check_salary(job["salary_min"], job["salary_max"], job["currency"],
                                           job["salary_period"], profile["min_salary_aed_month"])
        verdict = str(data.get("verdict", "")).strip().capitalize()
        result.verdict = verdict if verdict in ("Apply", "Skip") else None
        result.reason = str(data.get("reason", ""))
        result.note = str(data.get("cover_note") or "").strip()
        if result.note:
            result.unsupported_claims = tools.find_unsupported_claims(result.note, profile, result.match["missing"])
    except DailyLimitReached:
        raise
    except Exception as err:  # noqa: BLE001
        result.error = f"{type(err).__name__}: {err}"[:300]
    result.steps = 1
    result.tokens = usage.total_tokens
    result.seconds = round(time.perf_counter() - start, 2)
    return result
