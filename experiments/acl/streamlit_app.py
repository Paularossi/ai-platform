"""Local Streamlit interface to the same ACL runner used by the CLI."""
import json
import os

import streamlit as st
from dotenv import load_dotenv

from core.llm.providers import API_KEY_ENV_VARS
from experiments.acl import acl_batch as batch
from experiments.acl.protocol import load_config, pack_text

LABELS = {"E0": "No evidence", "E1": "Limited evidence", "E2": "Extended evidence"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def transcript(record):
    data = record["transcript"]
    st.caption(f'{record["run_id"]} · {record["setup"]["models"]["panel_writer"]} · {record["status"]}')
    if data["brief"]:
        st.subheader("Municipal policy brief")
        st.text(data["brief"])
        if data["brief_over_limit"]:
            st.warning(f'Brief exceeds 200 words ({data["brief_word_count"]} words).')
    with st.expander(f'Opening statements ({len(data["statements"])}/5)', expanded=not data["brief"]):
        for role, statement in data["statements"].items():
            st.write(f"**{role}**")
            st.text(statement)
    with st.expander(f'Peer reviews ({len(data["reviews"])}/20)'):
        for row in data["reviews"]:
            st.write(f'**{row["reviewer"]} → {row["target"]}**')
            st.text(row["justification"])
            st.caption(" · ".join(f"{k.replace('_',' ')} {v:g}" for k, v in row["scores"].items()))
    with st.expander("Run settings and API diagnostics"):
        st.json({k: record[k] for k in ("setup", "usage", "calls", "failures")}, expanded=False)


def results():
    files = sorted(batch.OUTPUT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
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
        transcript(json.loads(raw))
    except (ValueError, KeyError, TypeError):
        st.warning("This file does not match the ACL generation format.")


def setup():
    cfg = load_config()
    mode = st.radio("Run type", ["pilot", "production"], horizontal=True, format_func=str.title)
    left, right = st.columns(2)
    m = left.selectbox("Model assignment", [*cfg["assignments"], "All"],
                       format_func=lambda x: x if x == "All" else
                       f'{x} · {cfg["models"][cfg["assignments"][x]["panel_writer"]]}')
    e = right.selectbox("Evidence", [*LABELS, "All"],
                        format_func=lambda x: x if x == "All" else f"{x} · {LABELS[x]}")
    assignment = None if m == "All" else m
    condition = None if e == "All" else e
    st.table([{"ID": key, "Panel and writer": cfg["models"][row["panel_writer"]],
               "Judge A": cfg["models"][row["judge_a"]], "Judge B": cfg["models"][row["judge_b"]]}
              for key, row in cfg["assignments"].items() if not assignment or key == m])
    st.caption("Medium effort · 5 statements · 20 reviews · 1 brief. Judges are assigned for later analysis.")
    with st.expander("Question, evidence and prompts"):
        st.write(cfg["topic"])
        for key in LABELS:
            if not condition or key == condition:
                st.text(pack_text(cfg, key) or "No background supplied.")
        st.json({k: cfg[k] for k in ("roles", "criteria", "prompts")})
    pending = list(batch.pending_runs(cfg, mode, assignment, condition, batch.OUTPUT))
    if not pending:
        st.success("All matching runs are complete. See Results for the transcripts.")
        return
    n = st.number_input("Runs to start or resume", 1, len(pending), 1)
    selected = pending[:n]
    ids = [cell[0] for cell, _ in selected]
    with st.expander(f"Selected runs ({n} of {len(pending)} pending)", expanded=n <= 3):
        for (rid, _, _), status in selected:
            st.text(f"{rid} · {status}")
    retry = any(status == "failed" for _, status in selected)
    confirmed = not retry or st.checkbox("Resume failed runs from their last accepted response")
    keys = {API_KEY_ENV_VARS[cfg["assignments"][cell[1]]["panel_writer"]] for cell, _ in selected}
    missing = sorted(key for key in keys if not os.getenv(key))
    if missing:
        st.warning("Set these keys in the project .env file: " + ", ".join(missing))
    st.caption(f"Up to {11*n} generation calls. Each run saves automatically in experiments/acl/results/.")
    if not st.button(f"Start {n} paid {mode} run" + ("s" if n > 1 else ""), type="primary",
                     disabled=bool(missing) or not confirmed, key="acl_start"):
        return
    bar = st.progress(0)
    latest = st.empty()

    def progress(rid, phase, agent):
        record = read(batch.OUTPUT / f"{rid}.json")
        data = record["transcript"]
        completed = len(data["statements"]) + len(data["reviews"]) // 4 + bool(data["brief"])
        bar.progress((ids.index(rid)*11 + completed)/(n*11), text=f"{rid} · {phase} · {agent}")
        if phase == "contribution":
            latest.text(data["statements"][agent])
        elif phase == "peer_review":
            latest.text("\n\n".join(r["target"] + " · " + r["justification"]
                                     for r in data["reviews"] if r["reviewer"] == agent))
        else:
            latest.text(data["brief"])

    try:
        batch.run_batch(mode, assignment=assignment, condition=condition, limit=n, live=True,
                        retry=retry, output=batch.OUTPUT, progress=progress, expected_ids=ids)
    except Exception as exc:
        st.error(f"Run stopped ({type(exc).__name__}). Check Results before retrying.")
        if isinstance(exc, (ValueError, RuntimeError)) and str(exc).startswith(
                ("Batch locked", "Study inputs changed", "The run selection changed")):
            st.warning(str(exc))
        return
    st.session_state.acl_result = ids[-1] + ".json"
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
