# JobFit Agent

**Live demo:** https://jobfit-agent-az.streamlit.app/

A tool-using AI agent that screens job ads for me: it reads an ad, checks it against my real skills and my salary floor, decides Apply or Skip, drafts a short cover note that only claims skills I have, and logs the result to a tracker. It is evaluated against a single-prompt baseline on hand-labelled job ads.

**Status:** in progress. Evaluation on 30 labelled ads runs in January 2027; results will be added here.

## Problem

Screening job ads by hand is slow, and LLM-written cover notes often claim skills the applicant doesn't have. I wanted an agent that makes the same decision I would, shows its reasoning step by step, and never invents experience.

## Data

- `skills.json`: my skills, each with aliases, plus the evidence behind them (from my CV).
- `data/labels.csv`: job ads I labelled myself (title, location, salary, required skills, Apply/Skip). The raw ad text stays local in `data/private/` and is not published.
- `data/samples/`: 3 made-up ads for testing and the demo.

## Approach

The agent is an LLM in a loop that chooses which tool to call next:

| Tool | What it does | Type |
| --- | --- | --- |
| `extract_job` | Pulls title, company, location, salary, skills, experience into a fixed schema | LLM, JSON output validated with Pydantic |
| `match_skills` | Matches required skills against `skills.json` (so "Java" never matches "JavaScript") | Python |
| `check_salary` | Converts to AED per month and compares with the floor | Python |
| `draft_cover_note` | Writes a note using only matched skills, then scans it for unsupported claims | LLM + Python check |
| `log_to_tracker` | Appends the verdict to `tracker.csv` | Python |

The baseline does the same job in one prompt with no tools. Both are scored on:

- extraction accuracy (title, location, salary)
- Apply/Skip agreement with my own label
- claim-free rate: cover notes with no skill that isn't in `skills.json`
- tool calls, tokens and seconds per ad

## Results

Coming in January 2027.

## Tools

Python, Groq API (`openai/gpt-oss-20b`), Pydantic, pytest, matplotlib, Streamlit (hosted on Streamlit Community Cloud).

## Run it

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then paste your Groq key into .env
python -m pytest              # tests, no API key needed
python run.py data/samples/s1.txt --dry-run
python eval.py --samples
streamlit run app.py
```

## Author

Ammar Zuhair · [GitHub](https://github.com/AmmarZuhairBatah) · [LinkedIn](https://www.linkedin.com/in/ammar-zuhair-b37878380)
