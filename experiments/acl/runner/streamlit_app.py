"""Local Streamlit interface to the same ACL runner used by the CLI."""
import json
import os

import streamlit as st
from dotenv import load_dotenv

from core.llm.providers import API_KEY_ENV_VARS
from experiments.acl.runner import acl_batch as batch
from experiments.acl.runner.protocol import load_config, pack_text

LABELS = {"E0": "No evidence", "E1": "Limited evidence", "E2": "Extended evidence"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def transcript(record):
    data = record["transcript"]
    st.caption(f'{record["run_id"]} · {record["setup"]["models"]["panel_writer"]} · {record["status"]}')
    if record.get("reused_from"):
        models = record["setup"]["models"]
        st.info(f'Reused {record["reused_from"]} · Judge A {models["judge_a"]} · Judge B {models["judge_b"]}')
    if data["brief"]:
        st.subheader("Municipal policy brief")
        st.text(data["brief"])
        if data["brief_over_limit"]:
            limit = record["setup"].get("word_limits", {}).get("writer", 200)
            st.warning(f'Brief exceeds {limit} words ({data["brief_word_count"]} words).')
    if "word_counts" in data:
        with st.expander("Word counts and limits"):
            st.json(record["setup"]["word_limits"])
            st.json(data["word_counts"])
            st.write("Statements over limit", data["over_limit"])
            st.table([{k: row[k] for k in ("reviewer", "target", "word_count", "over_limit")}
                      for row in data["reviews"]])
    with st.expander(f'Opening statements ({len(data["statements"])}/5)', expanded=not data["brief"]):
        for role, statement in data["statements"].items():
            st.write(f"**{role}**")
            st.text(statement)
    if "revisions" in data:
        with st.expander("Round 2 · revised statements"):
            for role, statement in data["revisions"].items():
                st.write(f"**{role}**")
                st.text(statement)
        parent = record["setup"].get("paired_with")
        folder = batch.run_dir(batch.runs_dir(record["mode"]), record["run_id"])
        if parent and (folder / f"{parent}.json").exists():
            original = read(folder / f"{parent}.json")["transcript"]
            with st.expander("Compare with one round"):
                st.text(original["brief"])
                st.table([{"Role": role, "Opening": data["statements"][role].splitlines()[0],
                           "Revision": text.splitlines()[0]} for role, text in data["revisions"].items()])
    with st.expander(f'Peer reviews ({len(data["reviews"])}/20)'):
        for row in data["reviews"]:
            st.write(f'**{row["reviewer"]} → {row["target"]}**')
            st.text(row["justification"])
            st.caption(" · ".join(f"{k.replace('_',' ')} {v:g}" for k, v in row["scores"].items()))
    with st.expander("Run settings and API diagnostics"):
        st.json({k: record[k] for k in ("setup", "usage", "calls", "failures")}, expanded=False)


def results():
    files = sorted((p for mode in ("pilot", "production") for suffix in ("", "-R2") for p in
                    batch.run_files(batch.runs_dir(mode), mode, f"B[0-9][0-9]-M[1-6]-E[0-2]{suffix}.json")),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("No local results yet.")
        return
    names = {p.name: p for p in files}
    if st.session_state.get("acl_result") not in names:
        st.session_state.acl_result = files[0].name
    selected = st.selectbox("Saved run", list(names), key="acl_result")
    raw = names[selected].read_bytes()
    st.download_button("Download JSON", raw, file_name=selected, mime="application/json")
    try:
        record = json.loads(raw)
        transcript(record)
        companion = names[selected].with_name(names[selected].stem + "-measurement.json")
        if companion.exists():
            result = read(companion)
            st.subheader("Unaddressed loss")
            st.download_button("Download measurement JSON", companion.read_bytes(),
                               file_name=companion.name, mime="application/json")
            if result["source_hash"] != batch.digest(record):
                st.warning("The transcript changed after measurement.")
            elif result["status"] != "complete":
                st.warning("Measurement incomplete. Inspect the saved steps before retrying.")
                if result.get("failures"):
                    last = result["failures"][-1]
                    st.text(f'{last["step"]}: {last.get("reason", last["error"])}')
            else:
                from experiments.acl.runner.measurement import refresh_quotes
                if refresh_quotes(result, record["transcript"]):
                    st.caption("Formatting-only quote mismatches corrected here. Downloaded JSON retains original labels.")
                if "revisions" in record["transcript"]:
                    from experiments.acl.runner.measurement import revision_metrics
                    revision_metrics(result)
                    st.caption("Sensitivity analysis | Brief 2 | Engagement in peer reviews or revised statements")
                else:
                    st.caption("Main analysis | Brief 1 | Peer-review engagement")
                stats = result["metrics"]
                st.table([{"Analysis": label, **{k: stats[key][k] for k in
                          ("eligible", "loss", "attrition", "rho", "engagement", "coverage")}}
                          for key, label in (("judge_a", "Judge A"), ("judge_b", "Judge B"),
                                             ("agreed", "Both labels agree"))])
                st.caption("Loss uses all eligible considerations. Rho uses omitted considerations only.")
                if "review_only_metrics" in result:
                    with st.expander("Additional definitions for Brief 2"):
                        st.table([{"Judge": key, "Loss counting reviews only": result["review_only_metrics"][key]["loss"],
                                   "Loss counting R2 only": result["revision_only_metrics"][key]["loss"]}
                                  for key in ("judge_a", "judge_b")])
                with st.expander("Agreement and inventory checks"):
                    st.json(stats["agreement"])
                    st.json(result["verification"], expanded=False)
                with st.expander("Inspect classifications"):
                    cid = st.selectbox("Opening consideration", list(result["inventory"]),
                                       key=f"item_{selected}")
                    st.json(result["inventory"][cid])
                    for key in ("judge_a", "judge_b"):
                        st.write(key, stats[key]["outcomes"].get(cid, "Universal"))
                        st.json({task: result["labels"][key][task].get(cid)
                                 for task in ("engagement", "revision_engagement", "coverage") if task in result["labels"][key]})
    except (ValueError, KeyError, TypeError):
        st.warning("This file does not match the ACL generation format.")


def setup():
    cfg = load_config()
    mode = st.radio("Run type", ["pilot", "production"], horizontal=True, format_func=str.title)
    rounds = st.radio("Contribution rounds", [1, 2, "both"], horizontal=True, key="acl_rounds")
    reverse = rounds == "both" and st.checkbox("Reverse judges on saved pairs", key="acl_reverse")
    if reverse:
        st.caption("Reuses recorded openings, reviews, revisions and both briefs. Only judges are called.")
    measure = rounds == "both" or st.checkbox("Run both judges automatically after generation", key="acl_measure")
    panel_workers = 1 if reverse else st.number_input("Concurrent panel calls", 1, 5, 2)
    workers = 1
    if measure:
        workers = st.number_input("Concurrent judge calls", 1, 8, 4)
        st.caption("Additional paid calls depend on inventory size. Paired runs also score the original if needed.")
    fresh = rounds == 2 and st.checkbox("Generate both rounds from scratch")
    if rounds == "both":
        st.caption("Both branches share openings and reviews. Includes two briefs and paid measurement by both judges.")
    if rounds == 2:
        st.caption("Revisions use all opening statements and written reviews. The writer receives the revisions and the same reviews.")
        if not fresh:
            st.caption("Paired mode reuses a completed one-round run. Only matching completed sources are available.")
    left, right = st.columns(2)
    choices = ["All", "M2", "M4", "M6"] if reverse else [*cfg["assignments"], "All"]
    m = left.selectbox("Model assignment", choices,
                       format_func=lambda x: x if x == "All" else
                       f'{x} · {cfg["models"][cfg["assignments"][x]["panel_writer"]]}')
    e = right.selectbox("Evidence", [*LABELS, "All"],
                        format_func=lambda x: x if x == "All" else f"{x} · {LABELS[x]}")
    assignment = None if m == "All" else m
    condition = None if e == "All" else e
    st.table([{"ID": key, "Panel and writer": cfg["models"][row["panel_writer"]],
               "Judge A": cfg["models"][row["judge_a"]], "Judge B": cfg["models"][row["judge_b"]]}
              for key, row in cfg["assignments"].items() if key in choices and (not assignment or key == m)])
    st.caption("Medium effort · 10 statements · 20 reviews · 2 briefs" if rounds == "both" else
               f"Medium effort · {5*rounds} statements · 20 reviews · 1 brief.")
    with st.expander("Question, evidence and prompts"):
        st.write(cfg["topic"])
        for key in LABELS:
            if not condition or key == condition:
                st.text(pack_text(cfg, key) or "No background supplied.")
        st.json({k: cfg[k] for k in ("roles", "criteria", "prompts")})
        if rounds != 1:
            st.text(batch.REVISION)
    try:
        pending = list(batch.pending_runs(cfg, mode, assignment, condition, batch.runs_dir(mode), rounds, fresh, measure, reverse))
    except ValueError as exc:
        st.warning(str(exc))
        return
    if not pending:
        st.info("No pending runs for this selection. See Results for saved transcripts.")
        return
    n = st.number_input("Runs to start or resume", 1, len(pending), 1)
    selected = pending[:n]
    ids = [cell[0] for cell, _ in selected]
    with st.expander(f"Selected runs ({n} of {len(pending)} pending)", expanded=n <= 3):
        for (rid, _, _), status in selected:
            st.text(f"{rid} · {status}")
    retry = any(status == "failed" for _, status in selected)
    confirmed = not retry or st.checkbox("Resume failed runs from their last accepted response")
    keys = set() if reverse else {API_KEY_ENV_VARS[cfg["assignments"][cell[1]]["panel_writer"]] for cell, _ in selected}
    if measure:
        keys.update(API_KEY_ENV_VARS[f] for cell, _ in selected for role, f in cfg["assignments"][cell[1]].items()
                    if not reverse or role != "panel_writer")
    missing = sorted(key for key in keys if not os.getenv(key))
    if missing:
        st.warning("Set these keys in the project .env file: " + ", ".join(missing))
    calls = 0 if reverse else 17 if rounds == "both" else 11 if rounds == 1 else (16 if fresh else 6)
    location = "production/runs/B01/ through B10/" if mode == "production" else "pilot/runs/"
    st.caption(f"Up to {calls*n} generation calls. Automatic saves in experiments/acl/{location}.")
    if not st.button(f"Start {n} paid {mode} run" + ("s" if n > 1 else ""), type="primary",
                     disabled=bool(missing) or not confirmed, key="acl_start"):
        return
    bar = st.progress(0)
    latest = st.empty()

    def progress(rid, phase, agent):
        if reverse:
            unit = rid.removesuffix("-R2")
            bar.progress((ids.index(unit) * 2 + agent) / (2 * n), text=f"{rid} · measured")
            return
        record = read(batch.run_dir(batch.runs_dir(mode), rid) / f"{rid}.json")
        data = record["transcript"]
        completed = len(data["statements"]) + len(data["reviews"]) // 4 + bool(data["brief"])
        completed += len(data.get("revisions", {})) - (10 if calls == 6 else 0)
        if rounds == "both" and rid.endswith("-R2"):
            completed += 1  # First brief
        unit = rid.removesuffix("-R2") if rounds == "both" else rid
        bar.progress((ids.index(unit)*calls + completed)/(n*calls), text=f"{rid} · {phase} · {agent}")
        if phase == "contribution":
            latest.text(data["statements"][agent])
        elif phase == "revision":
            latest.text(data["revisions"][agent])
        elif phase == "peer_review":
            latest.text("\n\n".join(r["target"] + " · " + r["justification"]
                                     for r in data["reviews"] if r["reviewer"] == agent))
        else:
            latest.text(data["brief"])

    try:
        batch.run_batch(mode, assignment=assignment, condition=condition, limit=n, live=True,
                        retry=retry, output=batch.runs_dir(mode), progress=progress, expected_ids=ids,
                        rounds=rounds, fresh=fresh, measure=measure, workers=workers, panel_workers=panel_workers,
                        reverse_judges=reverse)
    except Exception as exc:
        st.error(f"Run stopped ({type(exc).__name__}). Check Results before retrying.")
        if isinstance(exc, ValueError):
            st.warning(str(exc)[:240])
        elif isinstance(exc, RuntimeError) and str(exc).startswith(
                ("Batch locked", "Study inputs changed", "The run selection changed")):
            st.warning(str(exc))
        return
    st.session_state.acl_result = ids[-1] + ("-R2.json" if rounds == "both" else ".json")
    st.session_state.acl_notice = f"Saved {n} run(s). Open Results to review or download."
    st.rerun()


def main():
    load_dotenv(batch.ROOT / ".env")
    st.title("ACL 2027 · Stakeholder deliberation")
    if "acl_notice" in st.session_state:
        st.success(st.session_state.pop("acl_notice"))
    run, history = st.tabs(["Run experiments", "Results"])
    with run:
        setup()
    with history:
        results()
