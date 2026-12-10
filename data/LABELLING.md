# How to label job ads

Goal: 30 real, public job ads, each with your own judgement. The evals compare the agent's answers with yours.

For each ad:

1. Pick the next id: `a01`, `a02`, ... `a30`.
2. Copy the full ad text into `data/private/<id>.txt` (for example `data/private/a01.txt`).
   This folder is git-ignored: job ads belong to the companies that posted them, so they stay on your PC.
3. Add one row to `data/labels.csv` (Excel is fine, keep it saved as CSV):

| Column | What to write |
| --- | --- |
| id | Same as the file name, e.g. `a01` |
| url | Link to the ad |
| source | Indeed, NaukriGulf, LinkedIn, ... |
| date_found | YYYY-MM-DD |
| title | Job title exactly as in the ad |
| company | Company name |
| location | City first, e.g. `Dubai, UAE` |
| salary_aed_month | TOP of the salary range in AED per month, as a plain number (9000). Convert if needed (USD x 3.6725, yearly / 12). Leave blank if no salary is given |
| required_skills | Skills the ad asks for, separated by `;` |
| decision | `Apply` or `Skip`: your own honest call. Don't look at the agent's verdict first |
| notes | Anything useful |

Aim for a mix: about half Apply and half Skip, and at least 5 ads with no salary listed.

Ads a01-a15 were used to tune the agent's decision rule. Ads a16-a30 are the held-out test set: label them before
changing any prompt, and report their results as the main result.
See `data/samples/labels.csv` for 3 filled-in examples.
