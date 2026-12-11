"""Turn a SWE-agent trajectory into a list of Steps.

nebius/SWE-agent-trajectories (CC BY 4.0, 80,036 runs) stores each run as a
list of messages: a `system` message, then alternating `ai` (thought + one
shell command in a fenced block) and `user` (the environment's observation).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.S)
_WS = re.compile(r"\s+")


def est_tokens(text: str) -> int:
    """Cheap token estimate (~3.6 chars/token for code + English).

    Good enough for relative comparisons. For exact counts pass a tokenizer
    to `parse_trajectory(..., count=tok_fn)`.
    """
    return math.ceil(len(text) / 3.6) if text else 0


@dataclass
class Step:
    idx: int
    thought: str
    command: str
    action: str            # first word of the command, e.g. open, edit, python
    observation: str
    ai_tokens: int
    obs_tokens: int
    flags: set = field(default_factory=set)  # filled in by features.label_waste

    @property
    def tokens(self) -> int:
        return self.ai_tokens + self.obs_tokens


def _content(msg: dict) -> str:
    for k in ("text", "content", "message"):
        v = msg.get(k)
        if isinstance(v, str):
            return v
        if isinstance(v, list):  # OpenAI-style content parts
            return " ".join(p.get("text", "") for p in v if isinstance(p, dict))
    return ""


def split_thought_command(text: str) -> tuple[str, str]:
    blocks = _FENCE.findall(text or "")
    if not blocks:
        return text.strip(), ""
    cmd = blocks[-1].strip()
    thought = _FENCE.sub("", text).strip()
    return thought, cmd


def action_of(command: str) -> str:
    if not command:
        return "none"
    first = command.strip().split()[0]
    return first.split("/")[-1].lower()


def normalise_command(command: str) -> str:
    return _WS.sub(" ", command.strip())


def parse_trajectory(traj, count=est_tokens) -> tuple[str, list[Step]]:
    """Returns (system_prompt, steps)."""
    if isinstance(traj, str):
        traj = json.loads(traj)
    system = ""
    steps: list[Step] = []
    pending = None
    for msg in traj:
        role = (msg.get("role") or "").lower()
        if role == "system":
            system = msg.get("system_prompt") or _content(msg)
        elif role in ("ai", "assistant"):
            if pending is not None:
                steps.append(pending)
            text = _content(msg)
            thought, cmd = split_thought_command(text)
            pending = Step(len(steps), thought, cmd, action_of(cmd), "", count(text), 0)
        elif role in ("user", "tool", "observation") and pending is not None:
            obs = _content(msg)
            pending.observation += obs
            pending.obs_tokens += count(obs)
    if pending is not None:
        steps.append(pending)
    return system, steps
