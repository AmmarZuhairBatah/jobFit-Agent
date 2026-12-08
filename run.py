"""Screen one job ad from the terminal.

Usage:
  python run.py data/samples/s1.txt
  python run.py path/to/ad.txt --dry-run     # don't write to tracker.csv
"""
import argparse
import json
from pathlib import Path

from jobfit.agent import run_agent
from jobfit.llm import get_client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ad_file")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ad_text = Path(args.ad_file).read_text(encoding="utf-8")

    def show(step):
        result = json.dumps(step["result"], default=str)
        print(f"-> {step['tool']}({json.dumps(step['args'])})\n   {result[:300]}")

    res = run_agent(ad_text, get_client(), dry_run=args.dry_run, on_step=show)
    print("\nVERDICT:", res.verdict, "-", res.reason)
    if res.note:
        print("\nCOVER NOTE:\n" + res.note)
        print("\nUnsupported claims:", res.unsupported_claims or "none")
    print(f"\n{res.steps} tool calls, {res.tokens} tokens, {res.seconds}s")
    if res.error:
        print("ERROR:", res.error)


if __name__ == "__main__":
    main()
