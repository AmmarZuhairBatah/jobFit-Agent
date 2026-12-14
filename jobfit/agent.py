"""JobFit agent: an LLM that decides which tool to call next, in a loop."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import tools
from .llm import DailyLimitReached, Usage, chat

MAX_STEPS = 10

SYSTEM_PROMPT = """You are JobFit, an assistant that screens one job ad for {name}, a 2026 computer science graduate.
Use the tools, one at a time:
1. Call extract_job.
2. Call match_skills with the required_skills from extract_job.
3. Call check_salary with the salary fields from extract_job.
4. Decide the verdict. Apply only if ALL are true:
   - the job is in {locations}, or is fully remote (on-site anywhere else, e.g. Abu Dhabi or Al Ain, means Skip),
   - it is a technical, AI, automation or software role, not a {avoid} role,
   - years_experience is {max_years} or less, or not stated,
   - check_salary status is "ok" or "not_listed".
   The skill match score does NOT decide the verdict: a low score is fine, the candidate learns fast.
   Otherwise Skip.
5. If the verdict is Apply, call draft_cover_note.
6. Call log_to_tracker with the verdict and a one-sentence reason.
Then reply with a two-line summary: the verdict, and why.
If a tool returns an error, fix the input and try again once. Never invent skills or facts."""


def system_prompt(profile: dict) -> str:
    prefs = profile.get("preferences", {})
    return SYSTEM_PROMPT.format(
        name=profile["candidate"],
        locations=" or ".join(prefs.get("ok_locations", ["Dubai"])),
        avoid=" / ".join(prefs.get("avoid_role_types", ["sales"])),
        max_years=prefs.get("max_min_years_experience", 4),
    )


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "extract_job",
        "description": "Read the job ad and return title, company, location, salary fields, required skills and years of experience.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "match_skills",
        "description": "Compare the job's required skills with the candidate's real skills.",
        "parameters": {"type": "object", "properties": {
            "required_skills": {"type": "array", "items": {"type": "string"}},
        }, "required": ["required_skills"]},
    }},
    {"type": "function", "function": {
        "name": "check_salary",
        "description": "Convert the salary to AED per month and compare it with the candidate's floor.",
        "parameters": {"type": "object", "properties": {
            "salary_min": {"type": ["number", "null"], "description": "null if no salary is stated."},
            "salary_max": {"type": ["number", "null"], "description": "null if no salary is stated."},
            "currency": {"type": ["string", "null"], "description": "3-letter code, e.g. AED, or null."},
            "salary_period": {"type": ["string", "null"], "description": "month, year, week, day, hour, or null."},
        }},
    }},
    {"type": "function", "function": {
        "name": "draft_cover_note",
        "description": "Write a short cover note that only uses the candidate's matched skills. Call after match_skills, only for Apply.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "log_to_tracker",
        "description": "Save the job and the verdict to the tracker. Call once, last.",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": ["Apply", "Skip"]},
            "reason": {"type": "string"},
        }, "required": ["verdict", "reason"]},
    }},
]


@dataclass
class Result:
    system: str
    job: dict = field(default_factory=dict)
    match: dict = field(default_factory=dict)
    salary: dict = field(default_factory=dict)
    verdict: Optional[str] = None
    reason: str = ""
    note: str = ""
    unsupported_claims: list = field(default_factory=list)
    summary: str = ""
    trace: list = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    seconds: float = 0.0
    error: str = ""


class ToolBox:
    """Runs tool calls and keeps what they returned (the agent's working memory)."""

    def __init__(self, ad_text, profile, client, usage, tracker_path=tools.TRACKER_PATH, dry_run=False):
        self.ad_text = ad_text
        self.profile = profile
        self.client = client
        self.usage = usage
        self.tracker_path = Path(tracker_path)
        self.dry_run = dry_run
        self.state: dict = {}

    REPEATABLE_STATE = {"extract_job": "job", "match_skills": "match", "check_salary": "salary", "draft_cover_note": "note"}

    def next_step_hint(self) -> str:
        if "job" not in self.state:
            return "call extract_job"
        if "match" not in self.state:
            return "call match_skills"
        if "salary" not in self.state:
            return "call check_salary"
        return "decide Apply or Skip, call draft_cover_note only if Apply, then call log_to_tracker"

    def call(self, name: str, args: dict) -> dict:
        key = self.REPEATABLE_STATE.get(name)
        if key and key in self.state:
            # The model is repeating a step it already finished: don't spend tokens, point it forward.
            return {"already_done": True, "result": self.state[key],
                    "next": f"Do not call {name} again. Next: {self.next_step_hint()}."}
        if name == "extract_job":
            out = tools.extract_job(self.ad_text, self.client, self.usage)
            if "error" not in out:
                self.state["job"] = out
            return out
        if name == "match_skills":
            out = tools.match_skills(list(args.get("required_skills") or []), self.profile)
            self.state["match"] = out
            return out
        if name == "check_salary":
            out = tools.check_salary(args.get("salary_min"), args.get("salary_max"), args.get("currency"),
                                     args.get("salary_period"), self.profile["min_salary_aed_month"])
            self.state["salary"] = out
            return out
        if name == "draft_cover_note":
            if "job" not in self.state or "match" not in self.state:
                return {"error": "Call extract_job and match_skills first."}
            out = tools.draft_cover_note(self.state["job"], self.state["match"], self.profile, self.client, self.usage)
            self.state["note"] = out
            return out
        if name == "log_to_tracker":
            if "job" not in self.state:
                return {"error": "Call extract_job first."}
            verdict = args.get("verdict")
            if verdict not in ("Apply", "Skip"):
                return {"error": "verdict must be Apply or Skip."}
            job = self.state["job"]
            row = {
                "title": job.get("title", ""), "company": job.get("company", ""), "location": job.get("location", ""),
                "salary_aed_month_max": (self.state.get("salary") or {}).get("aed_month_max") or "",
                "match_score": (self.state.get("match") or {}).get("match_score", ""),
                "verdict": verdict, "reason": args.get("reason", ""),
            }
            out = tools.log_to_tracker(row, self.tracker_path, self.dry_run)
            self.state["logged"] = {"verdict": verdict, "reason": args.get("reason", "")}
            return out
        return {"error": f"Unknown tool {name}."}


def _assistant_message(msg) -> dict:
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in msg.tool_calls
        ]
    return out


def run_agent(ad_text: str, client, profile: Optional[dict] = None, tracker_path=tools.TRACKER_PATH,
              dry_run: bool = False, on_step=None) -> Result:
    profile = profile or tools.load_profile()
    usage = Usage()
    box = ToolBox(ad_text, profile, client, usage, tracker_path, dry_run)
    result = Result(system="agent")
    messages = [
        {"role": "system", "content": system_prompt(profile)},
        {"role": "user", "content": "Screen this job ad."},
    ]
    start = time.perf_counter()
    nudged = False
    try:
        for _ in range(MAX_STEPS):
            try:
                resp = chat(client, usage, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto")
            except Exception as err:  # noqa: BLE001
                # Groq rejects a tool call whose arguments don't match the schema (HTTP 400).
                # Tell the model what went wrong and let it try again, instead of crashing.
                if "tool call validation failed" not in str(err).lower():
                    raise
                result.trace.append({"tool": "(invalid tool call)", "args": {}, "result": {"error": str(err)[:300]}})
                messages.append({"role": "user", "content": (
                    "Your last tool call was rejected because its arguments did not match the tool's schema: "
                    f"{str(err)[:300]}. Call the tool again with valid arguments (use null where there is no value).")})
                continue
            msg = resp.choices[0].message
            messages.append(_assistant_message(msg))
            if not msg.tool_calls:
                if "logged" not in box.state and not nudged:
                    # The model stopped before giving a verdict: remind it once.
                    nudged = True
                    messages.append({"role": "user", "content": "You have not called log_to_tracker yet. "
                                     "Decide Apply or Skip and call log_to_tracker now."})
                    continue
                result.summary = (msg.content or "").strip()
                break
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args, out = {}, {"error": "Arguments were not valid JSON."}
                else:
                    out = box.call(call.function.name, args)
                step = {"tool": call.function.name, "args": args, "result": out}
                result.trace.append(step)
                if on_step:
                    on_step(step)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(out, default=str)})
        else:
            result.error = f"stopped after {MAX_STEPS} steps"
        if "logged" not in box.state and "job" in box.state:
            # Ran out of steps (or stopped) without a verdict: make the model give one, as a last step.
            messages.append({"role": "user", "content": "Stop now. Decide Apply or Skip using the rules and call log_to_tracker."})
            resp = chat(client, usage, messages=messages, tools=TOOL_SCHEMAS,
                        tool_choice={"type": "function", "function": {"name": "log_to_tracker"}})
            for call in resp.choices[0].message.tool_calls or []:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    continue
                out = box.call("log_to_tracker", args)
                step = {"tool": "log_to_tracker", "args": args, "result": out, "forced": True}
                result.trace.append(step)
                if on_step:
                    on_step(step)
            if "logged" in box.state:
                result.error = ""
    except DailyLimitReached:
        raise
    except Exception as err:  # noqa: BLE001
        result.error = f"{type(err).__name__}: {err}"[:300]

    s = box.state
    result.job = s.get("job", {})
    result.match = s.get("match", {})
    result.salary = s.get("salary", {})
    result.verdict = (s.get("logged") or {}).get("verdict")
    result.reason = (s.get("logged") or {}).get("reason", "")
    result.note = (s.get("note") or {}).get("note", "")
    result.unsupported_claims = (s.get("note") or {}).get("unsupported_claims", [])
    result.steps = len(result.trace)
    result.tokens = usage.total_tokens
    result.seconds = round(time.perf_counter() - start, 2)
    return result
