"""Streamlit demo: paste a job ad, watch the agent call its tools.

Run locally:  streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud the key comes from the app's Secrets settings.
try:
    for key in ("GROQ_API_KEY", "GROQ_MODEL"):
        if key in st.secrets:
            os.environ.setdefault(key, st.secrets[key])
except Exception:  # noqa: BLE001  (no secrets file locally is fine)
    pass

from jobfit.agent import run_agent  # noqa: E402
from jobfit.baseline import run_baseline  # noqa: E402
from jobfit.llm import DEFAULT_MODEL, get_client  # noqa: E402
from jobfit.tools import load_profile  # noqa: E402

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Junior AI Automation Engineer (made-up)": "s1.txt",
    "Senior ML Engineer (made-up)": "s2.txt",
    "Data Entry Assistant (made-up)": "s3.txt",
}

st.set_page_config(page_title="JobFit Agent", page_icon="🧭", layout="wide")
st.title("JobFit Agent")
st.caption(f"A tool-using AI agent that screens a job ad against my skills and salary floor. Model: `{DEFAULT_MODEL}` on Groq.")

profile = load_profile()
with st.sidebar:
    st.subheader("Candidate profile")
    st.write(f"**{profile['candidate']}**, {profile['location']}")
    st.write(f"Salary floor: {profile['min_salary_aed_month']:,} AED/month")
    st.write(", ".join(s["name"] for s in profile["skills"]))
    st.divider()
    st.markdown("[Source code](https://github.com/AmmarZuhairBatah/jobfit-agent)")

choice = st.selectbox("Start from a sample ad, or paste your own below", ["(paste my own)"] + list(SAMPLES))
default = "" if choice == "(paste my own)" else (ROOT / "data" / "samples" / SAMPLES[choice]).read_text(encoding="utf-8")
ad_text = st.text_area("Job ad", value=default, height=260, max_chars=8000)
compare = st.checkbox("Also run the single-prompt baseline")

MAX_RUNS = 5  # per visitor session, to protect the free Groq quota
runs = st.session_state.setdefault("runs", 0)
if runs >= MAX_RUNS:
    st.info(f"Demo limit reached ({MAX_RUNS} runs). Clone the repo to run it with your own Groq key.")

if st.button("Screen this ad", type="primary", disabled=not ad_text.strip() or runs >= MAX_RUNS):
    st.session_state["runs"] = runs + 1
    client = get_client()
    left, right = st.columns([3, 2]) if compare else (st.container(), None)
    with left:
        st.subheader("Agent")
        steps_box = st.status("Agent is working...", expanded=True)

        def show(step):
            with steps_box:
                st.markdown(f"**→ {step['tool']}**")
                if step["args"]:
                    st.json(step["args"], expanded=False)
                st.json(step["result"], expanded=False)

        res = run_agent(ad_text, client, profile, dry_run=True, on_step=show)
        steps_box.update(label=f"Done: {res.steps} tool calls, {res.tokens:,} tokens, {res.seconds}s", state="complete", expanded=False)
        if res.error:
            st.error(res.error)
        colour = "green" if res.verdict == "Apply" else "red"
        st.markdown(f"### :{colour}[{res.verdict or 'No verdict'}]")
        st.write(res.reason)
        c1, c2 = st.columns(2)
        c1.metric("Skill match", f"{res.match.get('match_score', 0):.0%}")
        aed = res.salary.get("aed_month_max")
        c2.metric("Salary (AED/month, max)", f"{aed:,.0f}" if aed else "Not listed")
        if res.match.get("missing"):
            st.write("Missing skills: " + ", ".join(res.match["missing"]))
        if res.note:
            st.markdown("**Cover note**")
            st.write(res.note)
            if res.unsupported_claims:
                st.warning("Unsupported claims found: " + ", ".join(res.unsupported_claims))
            else:
                st.success("No unsupported skill claims found.")
    if right is not None:
        with right:
            st.subheader("Baseline (one prompt, no tools)")
            base = run_baseline(ad_text, client, profile)
            if base.error:
                st.error(base.error)
            st.markdown(f"### {base.verdict or 'No verdict'}")
            st.write(base.reason)
            st.caption(f"{base.tokens:,} tokens, {base.seconds}s")
            if base.note:
                st.write(base.note)
                if base.unsupported_claims:
                    st.warning("Unsupported claims found: " + ", ".join(base.unsupported_claims))
