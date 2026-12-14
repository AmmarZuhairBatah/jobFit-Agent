"""Run the agent and the baseline on every labelled ad and save the results.

Usage:
  python eval.py --samples          # 3 made-up ads, to check everything works
  python eval.py                    # your labelled ads (data/labels.csv + data/private/<id>.txt)
  python eval.py --limit 5          # first 5 ads only
  python eval.py --fresh            # forget saved results and start again

Results are saved after every ad in results/cache.jsonl, so if Groq's daily token
limit is reached, run it again the next day and it carries on where it stopped.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from jobfit.agent import run_agent
from jobfit.baseline import run_baseline
from jobfit.llm import DEFAULT_MODEL, REASONING_EFFORT, DailyLimitReached, get_client
from jobfit.scoring import score
from jobfit.tools import load_profile

ROOT = Path(__file__).resolve().parent
METRICS = ["title_ok", "location_ok", "salary_ok", "decision_ok"]


def load_labels(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [row for row in csv.DictReader(f) if row.get("id", "").strip()]


DEV_LAST_ID = 15  # a01-a15 were used to tune the prompts; a16+ are held out for a fair test


def split_of(ad_id: str) -> str:
    digits = "".join(ch for ch in ad_id if ch.isdigit())
    return "test" if ad_id.startswith("a") and digits and int(digits) > DEV_LAST_ID else "dev"


def summarise(rows: list[dict], system: str, split: str = "all") -> dict:
    mine = [r for r in rows if r["system"] == system and (split == "all" or split_of(r["id"]) == split)]
    ok = [r for r in mine if not r["error"]]
    out = {"system": system, "split": split, "model": DEFAULT_MODEL, "n": len(mine), "errors": len(mine) - len(ok)}
    for m in METRICS:
        out[m.replace("_ok", "_accuracy")] = round(sum(r[m] for r in mine) / len(mine), 3) if mine else 0
    notes = [r for r in mine if r["claim_free"] is not None]
    out["notes_written"] = len(notes)
    out["claim_free_rate"] = round(sum(r["claim_free"] for r in notes) / len(notes), 3) if notes else ""
    for key in ("steps", "tokens", "seconds"):
        out[f"avg_{key}"] = round(sum(float(r[key]) for r in mine) / len(mine), 2) if mine else 0
    return out


def make_chart(summary: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Title", "Location", "Salary", "Apply/Skip", "No false claims"]
    keys = ["title_accuracy", "location_accuracy", "salary_accuracy", "decision_accuracy", "claim_free_rate"]
    colors = {"agent": "#7c5cff", "baseline": "#9ca3af"}
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, row in enumerate(summary):
        xs = [x + (i - 0.5) * width for x in range(len(keys))]
        values = [None if row[k] == "" else float(row[k]) * 100 for k in keys]
        bars = ax.bar(xs, [v or 0 for v in values], width, label=row["system"].capitalize(),
                      color=colors.get(row["system"], "#555"))
        ax.bar_label(bars, labels=["no notes" if v is None else f"{v:.0f}%" for v in values], fontsize=8)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of ads")
    which = "held-out ads" if summary[0]["split"] == "test" else "all ads"
    ax.set_title(f"JobFit Agent vs single-prompt baseline ({which}, n={summary[0]['n']}, {summary[0]['model']})")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", action="store_true", help="use the 3 made-up ads in data/samples")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=3.0, help="seconds between ads (free-tier rate limits)")
    parser.add_argument("--fresh", action="store_true", help="ignore saved results and run every ad again")
    args = parser.parse_args()

    data_dir = ROOT / "data" / ("samples" if args.samples else "private")
    labels_path = (ROOT / "data" / "samples" / "labels.csv") if args.samples else (ROOT / "data" / "labels.csv")
    out_dir = ROOT / "results" / ("samples" if args.samples else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(labels_path)
    if args.limit:
        labels = labels[: args.limit]
    client, profile = get_client(), load_profile()
    cache_path = out_dir / "cache.jsonl"
    if args.fresh and cache_path.exists():
        cache_path.unlink()
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cache[(row["id"], row["system"])] = row
    print(f"Model {DEFAULT_MODEL}, reasoning effort {REASONING_EFFORT}. {len(cache)} saved results reused.")

    rows, stopped = [], False
    for n, label in enumerate(labels, 1):
        ad_file = data_dir / f"{label['id']}.txt"
        if not ad_file.exists():
            print(f"SKIP {label['id']}: {ad_file} not found")
            continue
        ad_text = ad_file.read_text(encoding="utf-8")
        ran_any = False
        for system, runner in (("agent", lambda t: run_agent(t, client, profile, dry_run=True)),
                               ("baseline", lambda t: run_baseline(t, client, profile))):
            saved = cache.get((label["id"], system))
            if saved and not saved["error"] and saved.get("label_decision") == label.get("decision", ""):
                rows.append(saved)
                continue
            try:
                res = runner(ad_text)
            except DailyLimitReached as err:
                print(f"\nSTOPPED - Groq's daily token limit is used up ({err}).")
                print("Run `python eval.py` again tomorrow: it continues from here.")
                stopped = True
                break
            ran_any = True
            s = score(res, label)
            row = {
                "id": label["id"], "system": system, **s,
                "verdict": res.verdict, "label_decision": label.get("decision", ""),
                "pred_title": res.job.get("title", ""), "pred_location": res.job.get("location", ""),
                "pred_salary_aed_month": res.salary.get("aed_month_max"),
                "match_score": res.match.get("match_score", ""),
                "unsupported_claims": "; ".join(res.unsupported_claims),
                "note": res.note,
                "tool_sequence": " > ".join(t["tool"] + ("*" if t.get("forced") else "") for t in res.trace),
                "steps": res.steps, "tokens": res.tokens, "seconds": res.seconds, "error": res.error,
            }
            rows.append(row)
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
            flag = "OK " if s["decision_ok"] else "MISS"
            print(f"[{n}/{len(labels)}] {label['id']:<8} {system:<8} {flag} verdict={res.verdict} {res.error}")
        if stopped:
            break
        if ran_any:
            time.sleep(args.sleep)

    if stopped:
        print(f"{len(rows)} results saved so far. Summary is written once every ad has run.")
        return
    if not rows:
        raise SystemExit("FAIL - no ads were run. Check data/labels.csv ids match the .txt file names.")
    with (out_dir / "detailed_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for split in ("all", "dev", "test"):
        for system in ("agent", "baseline"):
            row = summarise(rows, system, split)
            if row["n"]:
                summary.append(row)
    with (out_dir / "summary_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    # The chart shows the held-out test ads when there are any, otherwise all ads.
    chart_split = "test" if any(r["split"] == "test" for r in summary) else "all"
    make_chart([r for r in summary if r["split"] == chart_split], out_dir / "eval-chart.png")
    for row in summary:
        print(row)
    print(f"OK - results saved in {out_dir}")


if __name__ == "__main__":
    main()
