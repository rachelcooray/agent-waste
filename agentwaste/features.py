"""Label wasted steps and compute per-trajectory features.

Waste categories (a step can have several):
  repeat        exact same command was already run earlier in the run
  retry_error   previous step errored and this step repeats its action type
                on the same target (blind retry)
  scroll_spam   4th+ consecutive scroll_up/scroll_down/goto (paging through a file)
  broken_edit   an edit the environment rejected (syntax error / lint failure)
  error         observation contains a traceback or command error
  no_command    the model produced no runnable command (format failure)
  cycle         this action-type pair already occurred twice in the last 8 steps
                (A,B,A,B,... ping-pong)

"Wasted tokens" = tokens of steps flagged repeat, retry_error, scroll_spam,
broken_edit, no_command or cycle. `error` alone is not counted as waste: a
test that fails can be informative.
"""
from __future__ import annotations

import re
from collections import Counter, deque

from .parse import Step, normalise_command

ERROR_PAT = re.compile(
    r"(Traceback \(most recent call last\)|SyntaxError|NameError|ModuleNotFoundError|"
    r"No such file or directory|command not found|Usage: |Error: |"
    r"Your proposed edit has introduced new syntax error|"
    r"File .* not found)", re.I)
BROKEN_EDIT_PAT = re.compile(
    r"(proposed edit has introduced new syntax error|Your changes have NOT been applied|"
    r"E999|IndentationError)", re.I)
SCROLL = {"scroll_up", "scroll_down", "goto"}
WASTE = {"repeat", "retry_error", "scroll_spam", "broken_edit", "no_command", "cycle"}


def _target(cmd: str) -> str:
    parts = cmd.split()
    return parts[1] if len(parts) > 1 else ""


EDITS = {"edit", "create", "str_replace_editor", "insert", "rm", "mv", "pip", "git"}


def label_waste(steps: list[Step]) -> list[Step]:
    last_seen: dict[str, int] = {}
    last_change = -1  # index of the most recent step that changed files/state
    scroll_run = 0
    recent_pairs: deque = deque(maxlen=8)
    prev = None
    for s in steps:
        s.flags = set()
        norm = normalise_command(s.command)
        if not norm:
            s.flags.add("no_command")
        elif norm in last_seen and s.action not in SCROLL and last_seen[norm] > last_change:
            # same command, and nothing was changed since it last ran: no new information
            s.flags.add("repeat")
        if ERROR_PAT.search(s.observation or ""):
            s.flags.add("error")
        if BROKEN_EDIT_PAT.search(s.observation or ""):
            s.flags.add("broken_edit")
        if prev is not None and "error" in prev.flags and s.action == prev.action \
                and _target(s.command) == _target(prev.command) \
                and s.action not in EDITS and s.action != "none":
            s.flags.add("retry_error")
        if norm:
            last_seen[norm] = s.idx
        if s.action in EDITS and "broken_edit" not in s.flags:
            last_change = s.idx
        scroll_run = scroll_run + 1 if s.action in SCROLL else 0
        if scroll_run >= 4:
            s.flags.add("scroll_spam")
        if prev is not None:
            pair = (prev.action, s.action)
            if pair[0] != pair[1] and list(recent_pairs).count(pair) >= 2:
                s.flags.add("cycle")
            recent_pairs.append(pair)
        prev = s
    return steps


def is_waste(s: Step) -> bool:
    return bool(s.flags & WASTE)


FEATURES = [
    "n_steps", "tokens", "waste_share", "repeat_rate", "error_rate",
    "broken_edit_rate", "scroll_rate", "cycle_rate", "no_command_rate",
    "edit_rate", "test_run_rate", "search_rate", "distinct_action_ratio",
    "mean_obs_tokens", "has_edited", "first_edit_step_frac",
]


def trajectory_features(steps: list[Step], upto: int | None = None) -> dict:
    """Features from the first `upto` steps (all steps if None).

    Computing them on a prefix is what lets us predict failure early.
    """
    ss = steps[:upto] if upto else steps
    n = len(ss)
    if n == 0:
        return {k: 0.0 for k in FEATURES}
    acts = Counter(s.action for s in ss)
    flag = Counter(f for s in ss for f in s.flags)
    tok = sum(s.tokens for s in ss)
    waste_tok = sum(s.tokens for s in ss if is_waste(s))
    edit_idx = next((s.idx for s in ss if s.action in ("edit", "create", "str_replace_editor")), None)
    return {
        "n_steps": n,
        "tokens": tok,
        "waste_share": waste_tok / tok if tok else 0.0,
        "repeat_rate": flag["repeat"] / n,
        "error_rate": flag["error"] / n,
        "broken_edit_rate": flag["broken_edit"] / n,
        "scroll_rate": sum(acts[a] for a in SCROLL) / n,
        "cycle_rate": flag["cycle"] / n,
        "no_command_rate": flag["no_command"] / n,
        "edit_rate": (acts["edit"] + acts["create"]) / n,
        "test_run_rate": (acts["python"] + acts["pytest"]) / n,
        "search_rate": (acts["search_dir"] + acts["search_file"] + acts["find_file"]
                        + acts["grep"] + acts["find"]) / n,
        "distinct_action_ratio": len(acts) / n,
        "mean_obs_tokens": sum(s.obs_tokens for s in ss) / n,
        "has_edited": float(edit_idx is not None),
        "first_edit_step_frac": (edit_idx / n) if edit_idx is not None else 1.0,
    }
