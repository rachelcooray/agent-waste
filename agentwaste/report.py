"""Figures and a self-contained HTML dashboard."""
from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

GREEN, RED, GREY, BLUE, AMBER = "#4C9A6A", "#C8553D", "#B9B9B9", "#3B6FB6", "#D98C2B"
ACTION_GROUPS = {
    "explore": ({"ls", "find_file", "search_dir", "search_file", "grep", "find", "cat"}, "#8DB3D9"),
    "read": ({"open", "goto", "scroll_up", "scroll_down"}, "#3B6FB6"),
    "edit": ({"edit", "create", "str_replace_editor"}, "#D98C2B"),
    "run": ({"python", "pytest", "bash", "pip"}, "#4C9A6A"),
    "submit": ({"submit"}, "#222222"),
}


def group_of(action: str) -> tuple[str, str]:
    for g, (acts, c) in ACTION_GROUPS.items():
        if action in acts:
            return g, c
    return "other", "#CFCFCF"


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_steps(per_run: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    mx = int(per_run.n_steps.quantile(0.98)) + 1
    bins = range(0, mx + 5, 5)
    for lab, col, name in [(1, GREEN, "Resolved"), (0, RED, "Not resolved")]:
        ax.hist(per_run[per_run.resolved == lab].n_steps.clip(upper=mx), bins=bins,
                alpha=0.6, color=col, label=name, density=True)
    ax.set_xlabel("Steps per run"); ax.set_ylabel("Share of runs")
    ax.legend(frameon=False); _clean(ax)
    return fig


def fig_waste_by_category(cat: pd.DataFrame):
    """cat: index=resolved label, columns=categories, values=share of all tokens."""
    fig, ax = plt.subplots(figsize=(6, 3.0))
    colors = [RED, AMBER, BLUE, "#7A5195", GREY, "#2F4B7C"]
    left = [0.0] * len(cat)
    for (c, col) in zip(cat.columns, colors):
        ax.barh(cat.index, cat[c], left=left, color=col, label=c)
        left = [a + b for a, b in zip(left, cat[c])]
    ax.set_xlabel("Share of all tokens spent on wasted steps")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    _clean(ax)
    return fig


def fig_auc(det: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(det.k, det.auc_logreg, "o-", color=BLUE, label="Logistic regression")
    ax.plot(det.k, det.auc_gbm, "s-", color=AMBER, label="Gradient boosting")
    if "auc_tokens_only" in det:
        ax.plot(det.k, det.auc_tokens_only, "^--", color=GREY, label="Baseline: tokens so far")
    ax.axhline(0.5, ls="--", color="#999", lw=1)
    ax.set_xlabel("Steps observed so far (k)"); ax.set_ylabel("AUC predicting failure")
    ax.set_ylim(0.4, 1.0); ax.legend(frameon=False); _clean(ax)
    return fig


def fig_timelines(runs: list[dict], n: int = 12):
    """One strip per run, one cell per step: colour = action, red dot = wasted."""
    ok = [r for r in runs if r["resolved"]][: n // 2]
    bad = [r for r in runs if not r["resolved"]][: n - len(ok)]
    sel = ok + bad
    if not sel:
        return None
    width = max(len(r["steps"]) for r in sel)
    fig, ax = plt.subplots(figsize=(min(14, 3 + width * 0.12), 0.38 * len(sel) + 1))
    for row, r in enumerate(sel):
        y = len(sel) - row
        for s in r["steps"]:
            _, c = group_of(s.action)
            ax.add_patch(plt.Rectangle((s.idx, y - 0.4), 0.9, 0.8, color=c, lw=0))
            if s.flags & {"repeat", "retry_error", "scroll_spam", "broken_edit", "no_command", "cycle"}:
                ax.plot(s.idx + 0.45, y, "o", ms=3, color=RED)
        ax.text(-1, y, "✓" if r["resolved"] else "✗", ha="right", va="center",
                color=GREEN if r["resolved"] else RED, fontsize=10)
    ax.set_xlim(-2, width + 1); ax.set_ylim(0, len(sel) + 1)
    ax.set_yticks([]); ax.set_xlabel("Step")
    handles = [Patch(color=c, label=g) for g, (_, c) in ACTION_GROUPS.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=RED, label="wasted step"))
    ax.legend(handles=handles, frameon=False, fontsize=7, ncol=6,
              loc="upper center", bbox_to_anchor=(0.5, -0.18))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return fig


def html_report(title: str, headline: list[str], sections: list[tuple[str, str, str]]) -> str:
    """sections: (heading, kind, payload) where kind is 'img' (base64) or 'table' (html)."""
    parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#666;--card:#fff;--line:#e6e3dc}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141414;--fg:#eee;--mut:#aaa;--card:#1f1f1f;--line:#333}}
img{{background:#fff;border-radius:6px}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,sans-serif;margin:0}}
main{{max-width:900px;margin:0 auto;padding:24px 16px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 8px}}
.k{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:16px 0}}
.k div{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;font-size:14px}}
img{{max-width:100%;height:auto}} table{{border-collapse:collapse;font-size:13px;width:100%;overflow-x:auto;display:block}}
th,td{{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
p.m{{color:var(--mut);font-size:13px}}
</style></head><body><main><h1>{html.escape(title)}</h1>
<p class="m">Built from nebius/SWE-agent-trajectories (CC BY 4.0).</p>
<div class="k">{''.join(f'<div>{h}</div>' for h in headline)}</div>"""]
    for heading, kind, payload in sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        parts.append(f'<img alt="{html.escape(heading)}" src="data:image/png;base64,{payload}">'
                     if kind == "img" else payload)
    parts.append("</main></body></html>")
    return "\n".join(parts)
