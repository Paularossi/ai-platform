# Multi-Agent Deliberation Platform

**ACL branch.** Run `streamlit run app/Main.py` for the [ACL study and paired sensitivity analysis](experiments/acl/README.md). The sections below describe the original platform on `main`.

A Streamlit app and command-line runner for structured debates between language models. The platform implements the OMAS (Orchestrated Multi-Agent System) framework from *Orchestration of Multi-Agent Systems as a Mechanism Design Problem*.

## Project structure

| Path | Purpose |
|---|---|
| [app/](app/) | Streamlit entry point and Setup, Debate and History pages |
| [core/agent_zero.py](core/agent_zero.py) and [core/agent.py](core/agent.py) | Moderator decisions and participant contributions |
| [core/hub.py](core/hub.py) and [core/protocols/](core/protocols/) | Message visibility, round order and peer review |
| [core/mechanisms/](core/mechanisms/) | Scoring, ECU balances, coalitions and weight updates |
| [core/llm/](core/llm/) | Provider adapters, web search, call logs and token usage |
| [core/db.py](core/db.py) and [core/exports/](core/exports/) | Supabase storage and HTML/PDF exports |
| [experiments/](experiments/) | Command-line runner and example configurations |
| [tests/](tests/) | Offline regression tests |

## Setup

Use Python 3.11. From the repository root in Windows PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The live app requires all three provider keys because Agent 0 can select a mixed panel. Enter them in Setup or create a local `.env` file in the repository root.

```dotenv
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
```

For shared history, set `SUPABASE_DB_URL` in `.env` or `.streamlit/secrets.toml`. Keep credentials out of Git.

```powershell
streamlit run app/Main.py
```

## Using the app

1. **[Setup](app/pages/1_Welcome.py)**. Enter the topic, select the moderator (Agent 0) and set limits on rounds, simultaneous panel size and total agents created. Optional final brief instructions go only to Agent 0.
2. **[Debate](app/pages/5_Run.py)**. Start the run and follow contributions, reviews, balances and moderator decisions. Agent 0 designs the panel and scoring rules, can revise the roster or instructions between rounds, and produces a final brief. The debate ends when Agent 0 stops it, the round limit is reached or the panel is empty.
3. **[History](app/pages/6_History.py)**. Browse saved debates, final briefs and API calls in the shared Supabase database. If saving fails, download the full JSON log before leaving the debate.

### Sources and search

- Upload text, code, data files, text-based PDFs or ZIP archives as shared context. Extracted content is sent to model providers and included in logs. PDF images are skipped.
- **Setup search** adds one research call before panel design and shares the briefing with participants.
- **Contribution search** lets panel members search while drafting. Peer reviews and subsequent moderator calls do not search. Both search options are off by default and can incur additional fees.

### Downloads

The Debate page offers an HTML transcript, a PDF brief, the full JSON log and a `.tex` file. The latter saves the brief verbatim. Request raw LaTeX in the final brief instructions if you plan to compile it.

The JSON log includes round summaries, peer scores, prompts, responses, model settings, errors and token usage. Check logs and transcripts for sensitive material before sharing.

## How a round works

1. **Contributions.** Panel members write independently within the round. Agent 0 sets whether they see no earlier contributions, the previous round or the full history.
2. **Peer review.** Each reviewer scores the other contributions from 0 to 1 on each quality dimension and justifies the scores. Review depth controls whether the reviewer sees the current contribution alone, the current and previous contributions, or the full trajectory. Optional hallucination and risk checks are enabled by default.
3. **Rewards and decisions.** Weighted peer scores determine experimental currency unit (ECU) earnings. Mutual consensus scores determine coalition membership. Missing reviews supply no scores. Agent 0 decides whether to continue.

| ECU condition | Balances | Dimension weights | Prior earnings |
|---|---|---|---|
| Transparent | Everyone | Exact | Everyone |
| Semi-transparent | Own | Noisy estimates (±20%) | Own |
| Opaque | Hidden | Hidden | Hidden |

Previous-round scores and earnings appear in contribution prompts only when history is visible. Opaque participants can still see peer scores.

## ECU calculation and social welfare

In round $t$, the [ECU ledger](core/mechanisms/ecu.py) averages the valid peer scores received by agent $i$ separately for each dimension $q$. The agent earns

$$
ECU_i^{(t)} = \sum_q w_q^{ECU}(t)\,\bar{s}_{iq}^{(t)}.
$$

With self-assessment enabled, a valid self-score replaces the peer mean in the formula with $(\bar{s}_{iq}^{(t)} + \lambda s_{iiq}^{(t)})/(1+\lambda)$. If any dimension lacks a peer score, the payout is unavailable and the agent's balance stays unchanged.

Social welfare uses fixed weights and the mean of all valid reviewer-to-participant scores on each dimension, $\bar{s}_q^{(t)}$.

$$
SW^{(t)} = \sum_q w_q^{SW}\,\bar{s}_q^{(t)}.
$$

With incomplete reviews, participants who receive more scores have more influence on that dimension. Welfare is unavailable if an entire dimension has no valid peer scores.

## Orchestrator

Reviewers allocate 100 importance points across dimensions. On scheduled, non-final rounds, the [orchestrator](core/mechanisms/orchestrator.py) normalizes each valid ballot and averages the resulting shares. Let $\hat{v}_q$ be the mean share for dimension $q$ and $t$ the round number, starting at 1.

$$
\tilde{w}_q = w_q^{ECU}(t) + \frac{\hat{v}_q}{t}.
$$

The orchestrator rescales these provisional weights to preserve the total and enforce the minimum weight. Without valid ballots, weights stay unchanged. Round logs record the payout weights in `ecu_weights` and the updated weights in `next_ecu_weights`.

## Coalition formation and convergence

The [coalition tracker](core/mechanisms/ecu.py) finds the largest group of at least two agents in which every pair gives each other a `consensus` score at or above the threshold $\tau$. A missing score in either direction disqualifies the pair. Ties go to the first group found.

In manual protocols, the [convergence check](core/hub.py) requires every agent to have contributed and all latest contributions to be identical. In the live app, forming a coalition does not automatically end the debate. Agent 0 decides whether to continue within the configured limits.

## Models and reasoning

| Provider | SDK | Models |
|---|---|---|
| **OpenAI** | `openai` | `gpt-6-luna`, `gpt-6.2-sol`, `gpt-6.1-terra` |
| **Anthropic** | `anthropic` | `claude-sonnet-5-6`, `claude-haiku-5-5`, `claude-opus-5-6` |
| **Google** | `google-genai` | `gemini-4-carbon`, `gemini-helium`, `gemini-4-neon` |

The moderator's **Reasoning effort** setting (`agent_zero.effort`) applies to setup search, panel design, round decisions and the final brief. Choose `low`, `medium` or `high`. These levels are specific to each model. All listed panel models use **medium** for contributions and peer reviews, independently of the moderator.

For Agent 0, **Platform default** (omit the field or use JSON `null`) uses no reasoning for Luna, low for the other listed GPT and Gemini models, and the provider default for Claude. Temperature is omitted. Explicitly selecting `"none"` on Luna or Terra enables the temperature slider. Call logs show the parameters sent.

The [provider adapters](core/llm/providers.py) define the model list and request settings. [Agent 0](core/agent_zero.py) and the [debate loop](core/protocols/agent_zero_loop.py) manage the panel and its decisions.

## Command-line experiments

The [batch runner](experiments/run_experiment.py) supports Agent 0 and manually configured panels. Preview the bundled examples without paid model calls.

```powershell
python experiments/run_experiment.py experiments/agent_zero_test.json --dry-run
python experiments/run_experiment.py experiments/chess_test.json --dry-run
```

Check the model IDs in the examples before removing `--dry-run` for a live run. The runner accepts a single configuration or a shared `base` with `scenarios` that override protocol settings. Manual panels support simultaneous (crowd) and sequential (gossip) contributions. Results go to `experiments/results/` as one JSON per scenario and a summary CSV.

## Offline tests

```powershell
python -m unittest discover -s tests
python -X utf8 tests/test_pipeline.py
```
