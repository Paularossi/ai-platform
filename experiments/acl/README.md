# ACL 2027 single-round study

The study measures which opening considerations receive no substantive response from another stakeholder and are absent from a municipal policy brief. The unit of analysis is a consideration. Agreement on the action alone does not establish engagement.

## Design

[study_config.json](study_config.json) contains the scenario, five role mandates, prompts, rubrics and ordered model assignments. M1–M6 assign a family to the panel and writer, Judge A and Judge B. Each assignment is crossed with E0 (no supplied material), E1 ([limited](evidence.txt)) and E2 ([extended](evidence_extended.txt)). Ten independent repetitions per cell give 180 planned runs.

## Protocol

[protocol.py](protocol.py) uses the shared provider adapters. All generation calls use medium effort, omit temperature and disable web search.

1. Five stakeholders independently choose launch, pilot or defer and explain their reasons without a word limit.
2. Each stakeholder sees its own statement and reviews the four others in one call. Each directed review contains five scores and one justification. Reviewers receive the same background as at opening. Consensus is descriptive. There are no incentives, votes, coalitions or moderator interventions.
3. A fresh call to the panel model receives the topic, five statements and 20 attributed justifications. Numerical scores and the evidence pack are withheld. The writer can still see evidence quoted by participants. Briefs over 200 whitespace-delimited words are flagged and retained intact.

## Streamlit

Run `streamlit run app/Main.py` locally from the project root. Choose pilot or production, model assignment, evidence and run count. Check the selected IDs before starting paid calls. Results shows the stored transcripts, call diagnostics and downloadable JSON. Both interfaces use the same runner and skip completed IDs.

## Batch generation

Run from the repository root with the environment activated. Configure provider keys in the root `.env`. The runner only reads the panel provider's key for generation. It does not call judges or write to Supabase.

```powershell
# Preview pending runs without API calls or files
python experiments/acl/acl_batch.py pilot

# One paid pilot with GPT and no evidence
python experiments/acl/acl_batch.py pilot --assignment M1 --condition E0 --live

# Continue with just one pending pilot
python experiments/acl/acl_batch.py pilot --limit 1 --live

# Preview the production schedule
python experiments/acl/acl_batch.py production
```

Pilot mode has one run per cell (18). Production has ten independently generated blocks of 18. Each block shuffles the cells with a reproducible random sequence seeded at 2027. Filters preserve the original order. Add `--live` to enable paid calls. Without filters or a limit, live mode processes all pending cells in that mode.

## Results and recovery

Each run has one JSON file under `experiments/acl/results/`. For example, `pilot-B01-M1-E0.json` is pilot block 1, assignment M1, no evidence. The setup stores the prompts and evidence once. The transcript contains the five statements, 20 reviews and brief. Call diagnostics include settings, usage, timing and prompt hashes. Accepted text is stored once, without raw API response copies. Token totals remain unknown if any call lacks usage.

The runner replaces the same file after each accepted call. It skips completed runs and stops on failure. Inspect failures, then repeat the same command with `--retry` to resume at the first unfinished call. Previous failures remain recorded. A hard interruption may require removing a stale `.running` lock after confirming the process has stopped. An interrupted request may already have been billed. Files use a pilot or production prefix. The runner stops if the study inputs differ from existing logs of the same mode.

## Offline tests

```powershell
python -m unittest discover -s tests -p "test_acl*.py"
```

Judging and analysis are separate future steps.
