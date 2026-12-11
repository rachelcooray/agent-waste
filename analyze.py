"""Where do AI agents waste their tokens?

  python analyze.py --n 3000 --out results          # stream 3,000 real runs from the Hub
  python analyze.py --n 3000 --model swe-agent-llama-70b --out results_70b
  python analyze.py --synthetic --out demo           # offline demo with fake runs

Opens nothing, writes results/dashboard.html plus CSVs.
"""
import argparse

from agentwaste.pipeline import analyse, build_runs, load_hf, synthetic_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="filter on model_name")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rows = synthetic_rows(a.n, a.seed) if a.synthetic else load_hf(a.n, a.seed, a.model)
    print(f"loaded {len(rows)} runs")
    s = analyse(build_runs(rows), a.out)
    for line in s["headline"]:
        print(" -", line.replace("<b>", "").replace("</b>", ""))
    print(f"dashboard: {a.out}/dashboard.html")


if __name__ == "__main__":
    main()
