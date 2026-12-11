"""Early failure detection: can we tell after k steps that a run will fail?

For each k we take every run that is still going at step k, compute features
on its first k steps only, and predict `failed` (not resolved).
Cross-validation is grouped by instance_id: the dataset has many runs per
GitHub issue, and letting the same issue appear in train and test would leak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES


def prefix_table(runs: list[dict], k: int) -> pd.DataFrame:
    """runs: [{'instance_id', 'resolved', 'steps', 'prefix_feats': {k: feats}, 'step_tokens'}]"""
    rows = []
    for r in runs:
        if len(r["steps"]) < k:
            continue
        f = r["prefix_feats"][k]
        rows.append({"instance_id": r["instance_id"], "run_id": r["run_id"],
                     "failed": int(not r["resolved"]),
                     "tokens_after": sum(r["step_tokens"][k:]), **f})
    return pd.DataFrame(rows)


def evaluate_k(df: pd.DataFrame, n_splits: int = 5, seed: int = 0,
               max_false_stop: float = 0.05) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURES].to_numpy(float)
    y = df["failed"].to_numpy()
    groups = df["instance_id"].to_numpy()
    n_groups = len(set(groups))
    if len(set(y)) < 2 or n_groups < 3:
        return {}
    gkf = GroupKFold(n_splits=min(n_splits, n_groups))
    oof = {"logreg": np.zeros(len(y)), "gbm": np.zeros(len(y)), "tokens_only": np.zeros(len(y))}
    t_col = FEATURES.index("tokens")
    for tr, te in gkf.split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        lr.fit(X[tr], y[tr])
        oof["logreg"][te] = lr.predict_proba(X[te])[:, 1]
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08,
                                            max_iter=200, random_state=seed)
        gb.fit(X[tr], y[tr])
        oof["gbm"][te] = gb.predict_proba(X[te])[:, 1]
        base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        base.fit(X[tr][:, [t_col]], y[tr])
        oof["tokens_only"][te] = base.predict_proba(X[te][:, [t_col]])[:, 1]

    out = {"n_runs": len(y), "fail_rate": y.mean()}
    for name, p in oof.items():
        out[f"auc_{name}"] = roc_auc_score(y, p)
    # stopping policy on the better model: stop a run if p >= t, where t keeps
    # the share of *successful* runs we would wrongly stop <= max_false_stop
    best = max(("logreg", "gbm"), key=lambda m: out[f"auc_{m}"])
    out["auc_best_lo"], out["auc_best_hi"] = grouped_auc_ci(y, oof[best], groups, seed=seed)
    p = oof[best]
    succ = np.sort(p[y == 0])
    t = succ[int(np.ceil((1 - max_false_stop) * len(succ))) - 1] if len(succ) else 1.0
    stop = p > t
    total_after = df["tokens_after"].sum()
    out.update({
        "best_model": best,
        "threshold": float(t),
        "failed_caught": float(stop[y == 1].mean()) if (y == 1).any() else float("nan"),
        "successes_lost": float(stop[y == 0].mean()) if (y == 0).any() else float("nan"),
        "tokens_saved_share": float(df.loc[stop, "tokens_after"].sum() / total_after) if total_after else 0.0,
    })
    out["_oof"] = p
    out["_curve"] = tradeoff_curve(y, p, df["tokens_after"].to_numpy())
    return out


def tradeoff_curve(y, p, tokens_after, rates=(0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)) -> list[dict]:
    """Tokens saved and failures caught at several false-stop rates."""
    succ = np.sort(p[y == 0])
    total = tokens_after.sum()
    rows = []
    for r in rates:
        t = succ[max(0, int(np.ceil((1 - r) * len(succ))) - 1)] if len(succ) else 1.0
        stop = p > t
        rows.append({"false_stop_target": r,
                     "successes_lost": float(stop[y == 0].mean()) if (y == 0).any() else float("nan"),
                     "failed_caught": float(stop[y == 1].mean()) if (y == 1).any() else float("nan"),
                     "tokens_saved_share": float(tokens_after[stop].sum() / total) if total else 0.0})
    return rows


def grouped_auc_ci(y, p, groups, iters: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI for AUC, resampling GitHub issues (not runs)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(iters):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(y[pick])) == 2:
            vals.append(roc_auc_score(y[pick], p[pick]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def explain(df: pd.DataFrame) -> pd.DataFrame:
    """Standardised logistic-regression coefficients (+ = pushes toward failure)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(df[FEATURES].to_numpy(float))
    lr = LogisticRegression(max_iter=2000, C=0.5).fit(X, df["failed"])
    return (pd.DataFrame({"feature": FEATURES, "coef": lr.coef_[0]})
            .assign(abs=lambda d: d.coef.abs()).sort_values("abs", ascending=False)
            .drop(columns="abs").reset_index(drop=True))
