# Your AI Agent Is Going in Circles

Where do coding agents waste their tokens, and can we tell a run is going to
fail after only a few steps?

## Why now
On OpenRouter, API keys it classifies as agentic sent 79% of tokens in
November 2026, up from 19% in December 2025
([State of AI 2026](https://openrouter.ai/state-of-ai/2026)). Every looping, failing run is paid for. A cheap early
warning that a run is going nowhere saves money and is a safety signal too.

## Data
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
(CC BY 4.0): 80,036 SWE-agent runs on real GitHub issues, each with the full
step-by-step log and whether the fix passed the tests. Failed runs average
58 steps vs 31 for resolved ones (dataset card). We stream a sample, so no
need to download the full 1.1 GB.

## What it measures
**Wasted step categories** (`agentwaste/features.py`):
| flag | meaning |
|---|---|
| `repeat` | same command again with nothing changed since it last ran |
| `retry_error` | blind retry of the action that just errored |
| `scroll_spam` | 4th+ consecutive scroll/goto (paging through a file) |
| `broken_edit` | edit rejected for syntax errors |
| `cycle` | A-B-A-B ping-pong between two actions |
| `no_command` | output had no runnable command |

Re-running a test **after an edit** is not counted as waste.

**Early failure detector** (`agentwaste/detector.py`): features from the
first k steps (k = 5, 10, 15, 20, 30) predict "not resolved". Logistic
regression and gradient boosting, **cross-validated grouped by GitHub issue**
(the dataset has several runs per issue; mixing them would leak). It also
simulates a stopping rule: stop a flagged run, allowing at most 5% of
successful runs to be stopped by mistake, and reports tokens saved.

**Statistics:** AUC 95% CIs resample GitHub issues; a tokens-so-far baseline shows whether behaviour adds signal beyond run length; H1 uses a one-sided Mann-Whitney test (`results/stats_h1.json`).

**Explainability:** standardised logistic coefficients at k = 10 show which
behaviours signal failure (e.g. repeats, scroll spam, no edit yet).

## Run it
Colab: open `notebooks/agent_waste_colab.ipynb`, upload this folder as
`agent-waste.zip`. Locally:
```bash
pip install -r requirements.txt
python analyze.py --n 3000 --out results            # real data
python analyze.py --synthetic --n 400 --out demo     # offline demo
```
Output: `results/dashboard.html` (self-contained, shareable) plus CSVs.

**Important:** run the "check the data format" cell first. The parser reads
each message's `text`/`content` field; if the real rows use another key, add it
in `parse._content`.

## Tests
`python -m pytest tests` (offline, synthetic runs). The numbers in the
synthetic demo are made up; only the real-data run counts.

## Paper angle
"Predicting coding-agent failure from the first k steps." Contributions: a
waste taxonomy for agent trajectories, a leakage-safe early-failure benchmark,
and a cost/benefit stopping rule. It also connects to your AgentWatch work:
both are about monitoring agent behaviour from its trace.

## Limits to state honestly
- Token counts are estimated from characters (fine for comparisons); swap in a
  real tokenizer for exact cost.
- Runs come from the dataset's own agents (open-weight models in SWE-agent);
  newer agents may behave differently.
- Waste rules are heuristics: hand-label 50 steps to report their precision.
