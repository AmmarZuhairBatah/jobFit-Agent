"""Screen one job ad from the terminal.

Usage:
  python run.py data/samples/s1.txt
  python run.py path/to/ad.txt --dry-run     # don't write to tracker.csv
  python run.py path/to/ad.txt --note        # always write a cover note, even on Skip
"""
import argparse
import json
from pathlib import Path

from jobfit import tools
from jobfit.agent import run_agent
from jobfit.llm import Usage, get_client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ad_file")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--note", action="store_true", help="draft a cover note even if the verdict is Skip")
    args = parser.parse_args()

    ad_text = Path(args.ad_file).read_text(encoding="utf-8")

    def show(step):
        result = json.dumps(step["result"], default=str)
        short = result if len(result) <= 300 else result[:300] + " ... (shortened, full text below)"
        print(f"-> {step['tool']}({json.dumps(step['args'])})\n   {short}")

    client, profile = get_client(), tools.load_profile()
    res = run_agent(ad_text, client, profile, dry_run=args.dry_run, on_step=show)
    print("\nVERDICT:", res.verdict, "-", res.reason)

    note, claims = res.note, res.unsupported_claims
    if args.note and not note and res.job:
        # Extra note on request; not part of the agent's own decision or the evals.
        match = res.match or tools.match_skills(res.job.get("required_skills", []), profile)
        out = tools.draft_cover_note(res.job, match, profile, client, Usage())
        note, claims = out["note"], out["unsupported_claims"]
        if note:
            print(f"\n(Cover note written on request, even though the verdict is {res.verdict})")
        else:
            print("\nWARNING: the model returned an empty cover note twice. Run the command again.")
    if note:
        print("\nCOVER NOTE:\n" + note)
        print("\nUnsupported claims:", claims or "none")
    print(f"\n{res.steps} tool calls, {res.tokens} tokens, {res.seconds}s")
    if res.error:
        print("ERROR:", res.error)


if __name__ == "__main__":
    main()
