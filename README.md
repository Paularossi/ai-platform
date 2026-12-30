# Whose Voice Survives? Unaddressed Loss in Multi-Agent LLM Deliberation

**ACL 2027 study** · [Results and figures](experiments/acl/production/analysis/) · [Study materials](experiments/acl/materials/) · [Reproduce the study](#reproduce-the-study)

When a policy brief leaves out a stakeholder's concern, did anyone address it first? We call an omission **unaddressed loss** when no other stakeholder substantively responds to the concern and the final brief fails to represent it adequately.

This branch (`acl_version`) contains the study code and aggregate results. For the general-purpose deliberation platform, see the [main branch](https://github.com/Paularossi/ai-platform/tree/main).

## Study design

Five simulated stakeholders advise a Dutch municipality on indoor air quality in childcare centers. Each writes an independent proposal and reviews the other four. A writer produces one brief from the opening proposals and another from the revised proposals, using the same reviews for both.

The study covers **90 deliberations** across three panel model families, three evidence conditions and ten repetitions. Two external judges evaluate the same deliberations twice, swapping who identifies the opening considerations and who checks that inventory.

## Explore the results

| File | What it shows |
|---|---|
| [Results](experiments/acl/production/analysis/results.csv) | Main estimates, paired comparisons and 95% bootstrap intervals |
| [Panel and evidence comparisons](experiments/acl/production/analysis/groups.csv) | Initially unanimous versus non-unanimous panels and the three evidence conditions |
| [Judge sensitivity](experiments/acl/production/analysis/judges.csv) | How estimates vary with inventory construction and classification |
| [Study checks](experiments/acl/production/analysis/checks.csv) | Action changes, inventory disputes, validation and run counts |

[Figure 1. Omissions by engagement](experiments/acl/production/analysis/fig1_omissions.png) · [Figure 2. Coverage by stakeholder](experiments/acl/production/analysis/fig2_stakeholders.png)

## Run locally

Use Python 3.11. From the repository root in Windows PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Open the study interface** with Streamlit.

```powershell
streamlit run app/Main.py
```

Live experiments incur API charges. Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GOOGLE_API_KEY` in a local `.env` file before starting a full run.

## Reproduce the study

**Redraw the figures offline** from the included results with `python experiments/acl/analysis/figures.py`. This requires Pillow and either Times New Roman or Liberation Serif.

**Rebuilding the tables requires local run records.** Git includes the aggregate results and figures. Raw transcripts, item-level judgments and pilot records are excluded.

The full JSON results for each production run, including deliberation transcripts and item-level judgments, are available from the authors upon request.

### Study materials and assignments

The [study configuration](experiments/acl/materials/study_config.json) defines the roles, models, prompts and review criteria. Participants receive no evidence (E0), [limited evidence](experiments/acl/materials/evidence.txt) (E1) or [extended evidence](experiments/acl/materials/evidence_extended.txt) (E2). The writer receives the statements and written reviews without numerical scores or a separate evidence pack.

| Panel and writer | Original assignment (A, B) | Reversed assignment (A, B) |
|---|---|---|
| GPT | M1: Claude, Gemini | M2: Gemini, Claude |
| Claude | M3: GPT, Gemini | M4: Gemini, GPT |
| Gemini | M5: GPT, Claude | M6: Claude, GPT |

Judge A extracts the opening inventory. Judge B flags disputed or missing items without changing the inventory. Both judges independently assess engagement and coverage using the [judge prompts](experiments/acl/materials/measurement_prompts.json). Reversal reuses the transcripts and briefs with a new inventory.

### Run a batch

Preview the pilot or the first production block without making API calls.

```powershell
python experiments/acl/runner/acl_batch.py pilot --rounds both --both-orders
python experiments/acl/runner/acl_batch.py production --rounds both --both-orders --block 1
```

Add `--live` for paid generation and judging. Each block covers all nine panel and evidence combinations. Run blocks 1 through 10 for the full study. Omitting `--block` selects all pending blocks. After resolving an error, repeat the same live command with `--retry`. Keep the study inputs unchanged to reuse completed checkpoints.

### Rebuild the results

The runner saves four JSON files per evaluation under `experiments/acl/production/runs/B01/` through `B10/`. A name such as `production-B01-M3-E2` identifies the block, model assignment and evidence condition. The `-R2` suffix identifies the revision and `-measurement` identifies judge records.

```powershell
python experiments/acl/analysis/analyse_results.py production --paper
```

This offline command checks all 180 paired evaluations and replaces the six files in [production/analysis](experiments/acl/production/analysis/). It includes constructed checks when self-test records are available in `experiments/acl/pilot/runs/`. Omit `--paper` to inspect an incomplete batch without replacing the paper results.

<details>
<summary>How to interpret the estimates</summary>

| Analysis | Evidence of engagement | Coverage |
|---|---|---|
| Primary (`r1_reviews`) | Peer reviews | Brief 1 |
| Sensitivity (`r2_combined`) | Peer reviews or revisions | Brief 2 |
| `r2_reviews` | Peer reviews only | Brief 2 |
| `r2_revisions` | Revisions only | Brief 2 |

Only stakeholders who did not introduce a consideration can count as responding to it. Universally raised items contribute to stakeholder coverage but are excluded from the loss denominator. Attrition is the share of eligible considerations omitted. Rho is the share of omissions without engagement.

Rates are averaged across deliberations. Both judge assignments evaluate the same 90 deliberations. The unanimity and evidence groups are two ways of dividing that sample. Initial unanimity varies by panel family, so the group differences are descriptive.

The analysis uses 10,000 paired bootstrap resamples of ten complete blocks (NumPy seed 2027). Intervals describe variation across repetitions of this case. Differences in percentage points use unrounded estimates. Inventory comparisons hold classifier identity fixed within each panel family.

</details>

### Checks

Run the offline tests with `python -m unittest discover -s tests -p "test_acl*.py"`. To preview the 16 constructed cases per judge model, run `python experiments/acl/runner/measure_batch.py selftest`. Adding `--live` makes paid API calls.
