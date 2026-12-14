import json

from fake_llm import FakeClient, text_reply, tool_reply
from jobfit.agent import run_agent
from jobfit.baseline import run_baseline
from jobfit.scoring import score

JOB = {"title": "Junior AI Automation Engineer", "company": "Northwind", "location": "Dubai, UAE",
       "salary_min": 7000, "salary_max": 9000, "currency": "AED", "salary_period": "month",
       "required_skills": ["Python", "SQL", "Excel"], "years_experience": 0}


def test_agent_full_run(tmp_path):
    client = FakeClient([
        tool_reply("extract_job"),
        text_reply(json.dumps(JOB)),                       # extract_job's own LLM call
        tool_reply("match_skills", {"required_skills": JOB["required_skills"]}),
        tool_reply("check_salary", {"salary_min": 7000, "salary_max": 9000, "currency": "AED", "salary_period": "month"}),
        tool_reply("draft_cover_note"),
        text_reply("I build Python and SQL automations."),  # draft_cover_note's own LLM call
        tool_reply("log_to_tracker", {"verdict": "Apply", "reason": "Good match."}),
        text_reply("Apply\nAll checks passed."),
    ])
    tracker = tmp_path / "tracker.csv"
    res = run_agent("ad text", client, tracker_path=tracker)
    assert res.error == ""
    assert [s["tool"] for s in res.trace] == ["extract_job", "match_skills", "check_salary", "draft_cover_note", "log_to_tracker"]
    assert res.verdict == "Apply" and res.match["match_score"] == 1.0
    assert res.salary["status"] == "ok" and res.unsupported_claims == []
    assert tracker.exists() and res.tokens == 8 * 15
    label = {"title": "Junior AI Automation Engineer", "location": "Dubai, UAE", "salary_aed_month": "9000", "decision": "Apply"}
    assert all(v for v in score(res, label).values())


def test_agent_tool_order_error_is_reported_back():
    client = FakeClient([
        tool_reply("draft_cover_note"),
        text_reply("Skip"),
    ])
    res = run_agent("ad", client, dry_run=True)
    assert res.trace[0]["result"] == {"error": "Call extract_job and match_skills first."}
    assert res.verdict is None


def test_agent_stops_after_max_steps():
    client = FakeClient([tool_reply("match_skills", {"required_skills": []}) for _ in range(10)])
    res = run_agent("ad", client, dry_run=True)
    assert "stopped after" in res.error


def test_baseline():
    data = {**JOB, "required_skills": ["Python", "AWS"], "verdict": "apply", "reason": "ok",
            "cover_note": "I know Python and AWS."}
    res = run_baseline("ad", FakeClient([text_reply(json.dumps(data))]))
    assert res.verdict == "Apply" and res.unsupported_claims == ["aws"]
    assert res.salary["aed_month_max"] == 9000


class SchemaError(Exception):
    pass


def test_agent_recovers_from_rejected_tool_call():
    client = FakeClient([
        tool_reply("extract_job"),
        text_reply(json.dumps({**JOB, "salary_min": None, "salary_max": None, "currency": None, "salary_period": None})),
    ])
    replies = [
        SchemaError("Error code: 400 - Tool call validation failed: parameters for tool check_salary did not match schema"),
        tool_reply("check_salary", {"salary_min": None, "salary_max": None, "currency": None, "salary_period": None}),
        tool_reply("log_to_tracker", {"verdict": "Skip", "reason": "test"}),
        text_reply("Skip"),
    ]
    original = client._create

    def create(**kwargs):
        if client.replies:
            return original(**kwargs)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client.chat.completions.create = create
    res = run_agent("ad", client, dry_run=True)
    assert res.error == ""
    assert [s["tool"] for s in res.trace] == ["extract_job", "(invalid tool call)", "check_salary", "log_to_tracker"]
    assert res.salary["status"] == "not_listed" and res.verdict == "Skip"


def test_agent_is_reminded_to_log_a_verdict():
    client = FakeClient([
        tool_reply("extract_job"),
        text_reply(json.dumps(JOB)),
        text_reply("I think this is a Skip."),            # stops without logging
        tool_reply("log_to_tracker", {"verdict": "Skip", "reason": "test"}),
        text_reply("Skip"),
    ])
    res = run_agent("ad", client, dry_run=True)
    assert res.verdict == "Skip"
    assert any("log_to_tracker" in str(m.get("content", "")) for m in client.requests[-1]["messages"] if m["role"] == "user")


def test_agent_repeats_are_cut_short_and_a_verdict_is_forced():
    client = FakeClient([tool_reply("extract_job"), text_reply(json.dumps(JOB))]
                        + [tool_reply("extract_job") for _ in range(9)]
                        + [tool_reply("log_to_tracker", {"verdict": "Skip", "reason": "forced"})])
    res = run_agent("ad", client, dry_run=True)
    assert res.trace[1]["result"]["already_done"] is True
    assert res.trace[-1].get("forced") and res.verdict == "Skip" and res.error == ""
    assert client.requests[-1]["tool_choice"]["function"]["name"] == "log_to_tracker"
