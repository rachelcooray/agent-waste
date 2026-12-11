"""Load runs, label waste, build tables, write the dashboard."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from . import report
from .detector import evaluate_k, explain, prefix_table
from .features import WASTE, is_waste, label_waste, trajectory_features
from .parse import parse_trajectory

KS = (5, 10, 15, 20, 30)


def load_hf(n: int, seed: int = 0, model: str | None = None) -> list[dict]:
    """Stream n random-ish rows from the Hub without downloading all 1.1 GB."""
    from datasets import load_dataset

    ds = load_dataset("nebius/SWE-agent-trajectories", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)
    rows = []
    for r in ds:
        if model and r["model_name"] != model:
            continue
        rows.append({"instance_id": r["instance_id"], "model_name": r["model_name"],
                     "target": bool(r["target"]), "exit_status": r["exit_status"],
                     "trajectory": r["trajectory"]})
        if len(rows) >= n:
            break
    return rows


def build_runs(rows: list[dict], ks=KS) -> list[dict]:
    runs = []
    for i, r in enumerate(rows):
        _, steps = parse_trajectory(r["trajectory"])
        label_waste(steps)
        runs.append({
            "run_id": i, "instance_id": r["instance_id"], "model": r.get("model_name", ""),
            "resolved": bool(r["target"]), "exit_status": r.get("exit_status", ""),
            "steps": steps, "step_tokens": [s.tokens for s in steps],
            "features": trajectory_features(steps),
            "prefix_feats": {k: trajectory_features(steps, k) for k in ks if len(steps) >= k},
        })
    return runs


def analyse(runs: list[dict], out: str | Path, ks=KS) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    per_run = pd.DataFrame([{"run_id": r["run_id"], "instance_id": r["instance_id"],
                             "model": r["model"], "resolved": int(r["resolved"]),
                             "exit_status": r["exit_status"], **r["features"]} for r in runs])
    per_run.to_csv(out / "per_run.csv", index=False)

    # tokens by waste category (a step's tokens go to its first waste flag)
    order = ["repeat", "retry_error", "broken_edit", "scroll_spam", "no_command", "cycle"]
    tok = {0: Counter(), 1: Counter()}
    total = {0: 0, 1: 0}
    for r in runs:
        lab = int(r["resolved"])
        for s in r["steps"]:
            total[lab] += s.tokens
            hit = next((f for f in order if f in s.flags), None)
            if hit:
                tok[lab][hit] += s.tokens
    cat = pd.DataFrame({("Resolved" if lab else "Not resolved"):
                        {c: tok[lab][c] / total[lab] if total[lab] else 0 for c in order}
                        for lab in (1, 0)}).T

    by_outcome = per_run.groupby("resolved")[["n_steps", "tokens", "waste_share", "repeat_rate",
                                              "error_rate", "scroll_rate", "cycle_rate"]].mean()
    by_outcome.index = by_outcome.index.map({1: "Resolved", 0: "Not resolved"})
    by_outcome.to_csv(out / "by_outcome.csv")
    h1 = waste_test(per_run)
    (out / "stats_h1.json").write_text(json.dumps(h1, indent=2))

    det_rows, explain_df, curve_rows = [], None, []
    for k in ks:
        df = prefix_table(runs, k)
        if len(df) < 30:
            continue
        res = evaluate_k(df)
        if not res:
            continue
        res.pop("_oof", None)
        for row in res.pop("_curve", []):
            curve_rows.append({"k": k, **row})
        det_rows.append({"k": k, **res})
        if k == 10:
            explain_df = explain(df)
    det = pd.DataFrame(det_rows)
    pd.DataFrame(curve_rows).to_csv(out / "tradeoff_curve.csv", index=False)
    det.to_csv(out / "early_detection.csv", index=False)
    if explain_df is not None:
        explain_df.to_csv(out / "explain_k10.csv", index=False)

    all_tok = sum(total.values())
    waste_tok = sum(sum(c.values()) for c in tok.values())
    fail_tok = total[0]
    headline = [
        f"<b>{len(runs):,}</b> agent runs, <b>{per_run.resolved.mean():.0%}</b> resolved",
        f"Failed runs average <b>{per_run[per_run.resolved == 0].n_steps.mean():.0f}</b> steps "
        f"vs <b>{per_run[per_run.resolved == 1].n_steps.mean():.0f}</b> for successful ones",
        f"<b>{waste_tok / all_tok:.0%}</b> of tokens go to wasted steps" if all_tok else "",
        f"<b>{fail_tok / all_tok:.0%}</b> of all tokens are spent on runs that fail" if all_tok else "",
    ]
    if len(det):
        best = det.loc[det.k.sub(10).abs().idxmin()]
        headline.append(
            f"After <b>{int(best.k)}</b> steps we can flag failures with AUC "
            f"<b>{max(best.auc_logreg, best.auc_gbm):.2f}</b>; stopping flagged runs saves "
            f"<b>{best.tokens_saved_share:.0%}</b> of later tokens while losing "
            f"<b>{best.successes_lost:.0%}</b> of successes")

    sections = [
        ("What runs look like (12 examples)", "img",
         report._png(report.fig_timelines(runs))) if runs else None,
        ("How long runs are", "img", report._png(report.fig_steps(per_run))),
        ("Where the wasted tokens go", "img", report._png(report.fig_waste_by_category(cat))),
        ("Averages by outcome", "table", by_outcome.round(3).to_html()),
    ]
    if len(det):
        sections += [("Can we spot a failing run early?", "img", report._png(report.fig_auc(det))),
                     ("Early detection details", "table", det.round(3).to_html(index=False))]
    if explain_df is not None:
        sections.append(("What predicts failure at step 10 (+ = more likely to fail)", "table",
                         explain_df.round(3).to_html(index=False)))
    page = report.html_report("Where AI Agents Waste Their Tokens",
                              [h for h in headline if h], [s for s in sections if s])
    (out / "dashboard.html").write_text(page, encoding="utf-8")
    summary = {"n_runs": len(runs), "headline": [h for h in headline if h]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def waste_test(per_run: pd.DataFrame, iters: int = 1000, seed: int = 0) -> dict:
    """H1: failed runs waste a larger share of tokens (Mann-Whitney U, one-sided)."""
    import numpy as np
    from scipy.stats import mannwhitneyu

    f = per_run.loc[per_run.resolved == 0, "waste_share"].to_numpy()
    r = per_run.loc[per_run.resolved == 1, "waste_share"].to_numpy()
    if len(f) == 0 or len(r) == 0:
        return {}
    u = mannwhitneyu(f, r, alternative="greater")
    rng = np.random.default_rng(seed)
    diffs = [np.median(rng.choice(f, len(f))) - np.median(rng.choice(r, len(r))) for _ in range(iters)]
    return {"median_waste_failed": float(np.median(f)), "median_waste_resolved": float(np.median(r)),
            "median_diff": float(np.median(f) - np.median(r)),
            "diff_lo": float(np.percentile(diffs, 2.5)), "diff_hi": float(np.percentile(diffs, 97.5)),
            "mannwhitney_p": float(u.pvalue), "n_failed": int(len(f)), "n_resolved": int(len(r))}


# ---------------------------------------------------------------- synthetic
def synthetic_rows(n: int = 300, seed: int = 0) -> list[dict]:
    """Fake trajectories in the nebius format, for tests and demos only.

    Failed runs are longer and loop more, mimicking the real dataset's
    reported 31 vs 58 average steps.
    """
    rng = random.Random(seed)
    files = ["src/core.py", "src/utils.py", "tests/test_core.py", "setup.py"]
    rows = []
    for i in range(n):
        ok = rng.random() < 0.35
        n_steps = max(6, int(rng.gauss(30 if ok else 55, 10)))
        loopiness = 0.05 if ok else 0.25
        traj = [{"role": "system", "system_prompt": "You are an autonomous programmer."}]
        last = None
        for j in range(n_steps):
            if j == n_steps - 1:
                cmd = "submit"
            elif last and rng.random() < loopiness:
                cmd = last
            else:
                kind = rng.choices(["search_dir", "open", "scroll_down", "edit", "python"],
                                   [2, 3, 2 if ok else 4, 3, 2])[0]
                f = rng.choice(files)
                cmd = {"search_dir": f'search_dir "{rng.choice(["foo", "bar", "Baz"])}"',
                       "open": f"open {f}", "scroll_down": "scroll_down",
                       "edit": f"edit {rng.randint(1, 90)}:{rng.randint(91, 120)}\n    x = 1\nend_of_edit",
                       "python": "python reproduce.py"}[kind]
            err = (not ok and rng.random() < 0.2) or (ok and rng.random() < 0.05)
            obs = ("Traceback (most recent call last):\n  ...\nNameError: x" if err
                   else "x" * rng.randint(200, 2000))
            traj.append({"role": "ai", "text": f"DISCUSSION\nLet me try.\n```\n{cmd}\n```"})
            traj.append({"role": "user", "text": obs})
            last = cmd
        rows.append({"instance_id": f"repo__proj-{i % 60}", "model_name": "mock",
                     "target": ok, "exit_status": "submitted", "trajectory": traj})
    return rows
