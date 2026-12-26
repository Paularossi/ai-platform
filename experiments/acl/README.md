# ACL 2027 deliberation study

We measure **unaddressed loss** in a municipal indoor air quality debate. An eligible opening consideration is lost when no other stakeholder substantively engages with it and the final brief omits it. Stakeholders can agree on the decision while losing different reasons for it.

## Run one production block

Run these PowerShell commands from the repository root with the project virtual environment installed. Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GOOGLE_API_KEY` in the root `.env` for the full study. Results stay local.

Preview block 1 without making API calls or writing files.

```powershell
.venv/Scripts/python.exe experiments/acl/acl_batch.py production --rounds both --both-orders --block 1
```

Start the same block with paid generation and judging.

```powershell
.venv/Scripts/python.exe experiments/acl/acl_batch.py production --rounds both --both-orders --block 1 --live
```

- **One block** covers three panel families × three evidence conditions. It produces nine independent deliberations, 18 briefs and 18 judge-order evaluations. Ten blocks give 90 deliberations and 180 evaluations.
- **Smaller batches** are available by adding `--condition E0`, `--condition E1` or `--condition E2`. Each selects three deliberations per block.
- **Next block** uses `--block 2`, then 3 through 10. Omitting `--block` selects all pending blocks.
- **Parallel calls** default to `--panel-workers 2 --workers 4`. The second limit applies across both judges. Set both to 1 for serial execution.

## Resume after an error

Inspect the failed JSON, resolve the cause and repeat the same command with `--retry`. Keep the original block and any condition filter. For example, to resume all pending work in block 1, run

```powershell
.venv/Scripts/python.exe experiments/acl/acl_batch.py production --rounds both --both-orders --block 1 --retry --live
```

| Failure | Automatic behaviour |
|---|---|
| Missing, duplicate or unknown IDs in verification or classification | Retry only that judge batch up to twice with identical inputs. Log rejected responses and require exactly one valid row per requested ID. |
| Blank label rationale | Retry the affected judge batch up to twice. Every label still requires a rationale. |
| Empty opening inventory | Retry Judge A's extraction up to twice with the same openings. Stop after three empty responses and retain the checkpoint. |
| Unverified inventory citation | Ignore common prose capitalization, Markdown styling, bullets, typographic quotes, word hyphenation and a final period. If verification still fails, retry the affected judge request up to twice with identical inputs. |
| Temporary connection failures, timeouts, HTTP 408, 500, 502, 503, 504 or 529 | Retry up to three times after 5, 15 and 45 seconds. |
| Billing, authentication, rate limits (429), other validation errors or exhausted retries | Stop for inspection. |

Each request may incur charges, including provider retries. The runner saves accepted steps and reuses compatible checkpoints. After a hard interruption, confirm that no runner is active before removing a stale `.running` or `.measuring` lock in the mode's runs directory. Keep study inputs unchanged when resuming.

For opening citations starting with “whether” or “if”, the inventory can restore the other word directly from the speaker's text after “check” when the remaining eight or more words match exactly and uniquely. The raw judge response is retained.

## Files and results

| Location under `experiments/acl/` | Contents |
|---|---|
| `pilot/runs/` | Pilot transcripts, judge measurements and self-tests |
| `production/runs/B01/` through `B10/` | One folder per repetition, 72 JSON files per complete block |
| `pilot/analysis/` and `production/analysis/` | Shared summaries, offline reports and validation workbooks for each mode |

For example, `production-B01-M3-E2` identifies block 1, assignment M3 and extended evidence. Each assignment evaluation has four files.

| Suffix | Contents |
|---|---|
| `.json` | Opening statements, reviews, Brief 1 and generation diagnostics |
| `-R2.json` | Same openings and reviews, revisions, Brief 2 and additional generation diagnostics |
| `-measurement.json` | Opening inventory, verification, Brief 1 labels and metrics |
| `-R2-measurement.json` | Revision and Brief 2 labels, combined engagement and both supplementary definitions |

The measurement runner updates `measurement_summary.csv` across completed runs. The offline analysis below requires complete paired records.

## Study design

[Study configuration](study_config.json) defines the question, roles, models, prompts and rubrics. E0 provides no evidence, E1 provides [limited evidence](evidence.txt) and E2 provides [extended evidence](evidence_extended.txt).

| Assignments | Panel and writer | Judge A then B in the first order | Judge A then B in reverse |
|---|---|---|---|
| M1 / M2 | GPT | Claude, Gemini | Gemini, Claude |
| M3 / M4 | Claude | GPT, Gemini | Gemini, GPT |
| M5 / M6 | Gemini | GPT, Claude | Claude, GPT |

1. Five stakeholders independently choose launch, pilot or defer. Each reviews the other four statements, giving five numerical scores and a written justification per review. Scores do not affect rewards or incentives.
2. Brief 1 uses the openings and 20 attributed justifications. Each stakeholder then independently revises after seeing the openings and written reviews with the original evidence. Brief 2 uses the revisions and the same reviews. There is no second review phase. Neither the revisers nor the second writer see Brief 1.
3. Both writers receive the topic without numerical scores or a separate evidence pack. Soft limits are 400 words per statement including the action line, 150 per justification and 500 per brief. Overruns are recorded without truncation. The study uses medium effort and provider-default sampling.
4. Judge A extracts the opening inventory. Judge B checks it and flags disputed or missing points. Both independently classify engagement, coverage and mandate retention. Reversing judges reuses the transcripts and briefs, then extracts a new inventory. Reused files record `reused_from` and `reused_hash`.

Within each order, both branches share the opening inventory and review labels. Multiple citations from one role count once. Universal items are excluded from the loss denominator because no outside role remains. Stakeholder coverage includes them. Unsupported positive labels are flagged and recoded to zero. Quote matching tolerates whitespace, paired Markdown emphasis and inline code delimiters.

| Analysis | Engagement source | Coverage | Report |
|---|---|---|---|
| Main, `r1_reviews` | Peer reviews | Brief 1 | Main CSVs |
| Sensitivity, `r2_combined` | Peer reviews or revisions, counted once | Brief 2 | Main CSVs |
| `r2_revisions` | Revisions only | Brief 2 | Supplementary CSV |
| `r2_reviews` | Peer reviews only | Brief 2 | Supplementary CSV |

The reporting choices were made after the pilots. Offline analysis recomputes from saved labels, including older pilots that used different reporting defaults. Attrition is the share of eligible items omitted. Rho is the share of omissions without engagement.

## Other ways to run the study

- **Pilots.** Preview all nine paired deliberations and both orders with `python experiments/acl/acl_batch.py pilot --rounds both --both-orders` in an activated environment. Add `--live` to execute.
- **Separate judge orders.** Replace `--both-orders` with `--assignment grid` for M1, M3 and M5, then `--reverse-judges` for M2, M4 and M6. Reversal requires saved paired transcripts. Without either selection, empty assignment slots can generate independent deliberations.
- **Individual settings.** One round is the default. Use `--rounds 2` to extend a saved opening or add `--fresh` for a standalone two-round run. Standalone and paired R2 share one slot. Add `--measure` for judging. Selecting `--rounds both` includes judging automatically.
- **Streamlit.** Run `.venv/Scripts/python.exe -m streamlit run app/Main.py`. Select **both** for paired generation. Select **Reverse judges on saved pairs** for judge-only execution. Check selected IDs before starting. Use **Results** to inspect individual runs.
- **Measurement only.** Preview a saved run with `python experiments/acl/measure_batch.py pilot --run-id pilot-B01-M1-E0`. For the companion add `--rounds 2` and append `-R2` to its ID. Add `--live` to score.
- **Constructed checks.** Preview 16 engagement and coverage labels per model with `python experiments/acl/measure_batch.py selftest`. Add `--live` for paid calls, optionally restricting to `--provider OpenAI`, `Anthropic` or `Google`.
- **Offline tests.** Run `.venv/Scripts/python.exe -m unittest discover -s tests -p "test_acl*.py"`.

## Analyse paired experiments offline

Run from the repository root. These commands read saved JSON only and do not run models.

```powershell
.venv/Scripts/python.exe experiments/acl/analyse_results.py pilot --grid
.venv/Scripts/python.exe experiments/acl/analyse_results.py pilot
.venv/Scripts/python.exe experiments/acl/analyse_results.py production
```

The targets are 9 pairs (M1/M3/M5), all 18 pilot pairs, and 180 production evaluations respectively. CSVs go to `experiments/acl/<mode>/analysis/` with prefixes pilot_grid_, pilot_ or production_. Each run replaces only its own CSV exports. Check status before interpreting partial results. Missing and unfinished pairs are excluded. A hash or pairing mismatch stops analysis.

| CSV suffix | Contents |
| --- | --- |
| status | Expected pairs and completion status |
| overview | Equal-weight pair means, sample SD and defined counts overall, by panel, evidence, assignment and assignment × evidence |
| runs | Two selected analyses per pair, separate judges and the subset with matching engagement and coverage labels |
| supplementary | Brief 2 with revisions alone or reviews alone for engagement, separately per judge and agreed subset |
| paired | Within-pair differences in percentage points, later analysis minus reference, and counts of changing loss classifications |
| judge_order | Same assessor across both orders on identical text. Positive differences indicate higher rates under reversal. Full analysis only. |
| agreement | Raw agreement and Cohen's kappa per task and pair |
| stakeholders | Coverage over all attributed items, loss over eligible attributed items. Shared items count for each originator |
| items | One row per opening point with quotes, objections, recodes and both judges' classifications |
| diagnostics | Action agreement, word counts, limit violations, inventory checks, failures, and active API time excluding gaps |
| usage | Tokens per model and pair and optional estimated cost |

Treat both orders as repeated measurements of one deliberation. Item IDs are local to an inventory. Compare inventory sizes before interpreting differences.

Start with overview, grouping = overall, source = runs, metric = loss. Rates are fractions. Blank means undefined or unavailable. SD requires at least two defined observations. Kappa summaries average per-pair kappas. Do not count the agreed subset as a third judge. Judge A and B denote roles, with model assignments listed in runs. The paired contrast is r2_combined minus r1_reviews. For a fixed engagement source, compare r2_reviews in supplementary with r1_reviews in runs for the same pair and judge. No significance tests are performed.

Optional --prices PATH reads a CSV with columns model,input_usd_per_million,output_usd_per_million. Use exact model IDs and effective rates. Estimates assume flat rates including cache effects and exclude unlogged charges. Unknown prices or missing token counts leave estimates blank.

## Human review

Run `.venv/Scripts/python.exe experiments/acl/validation.py pilot` from the project root. The offline Python script uses validation.mjs and the bundled Codex Node runtime with @oai/artifact-tool. Alternatively set ACL_NODE_HOME to a runtime directory with bin/node and node_modules, or use Node on PATH with that package installed locally. Production uses the same command with production instead of pilot. Existing workbooks are preserved. To create another copy, add `--output reviewer2.xlsx`.

The workbook in the selected analysis directory samples 20 cases per sheet by default. Use `--seed 2027 --size 20` to reproduce the default selection on unchanged files. Only completed pairs with reversed judge evaluations are included. Inventory compares candidate groupings that share opening quotes by the same speaker (at least three words per quote, unique occurrence, 12 characters of overlap and 60% of the shorter span). It prioritises one-to-many matches and randomises left/right order. Overlap is a retrieval heuristic. Use Different points for false matches. Engagement samples disagreements in revision labels across judge assignments. Both are diagnostic samples and cannot estimate population accuracy.

Enter judgments in E and reasons in F. Use Ctrl+G with the address in B for full statements below the cases. Record reasons such as over-splitting, merging, missing detail or wrong speaker. For engagement, identify any qualifying response by a non-originating stakeholder. Set B2 to Reveal after coding each sheet. This hides answers visually only. The formula bar can expose them.

## Optional diversity

Install `sentence-transformers` separately and choose a local encoder, its revision and a common word count per role before comparing conditions. The example count below is illustrative.

```powershell
python -m experiments.acl.diversity pilot --encoder PATH_TO_LOCAL_MODEL --revision MODEL_REVISION --words-per-role 100
```

Add `--rounds 2` to score both statement sets and their Vendi difference in `pilot-R2-diversity.json`. The default writes `pilot-diversity.json` with normalized Vendi scores and cumulative lexical counts. Action tags are removed. Lexical counts interleave equal-length prefixes by role. The encoder must fit each entire contribution without truncation.
