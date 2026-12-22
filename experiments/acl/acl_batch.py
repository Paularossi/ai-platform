"""ACL generation runner. Preview by default. No judges are called here."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from core.llm.call_log import collect_calls
from core.llm.providers import API_KEY_ENV_VARS
from core.llm.usage import aggregate_model_usage
from experiments.acl.protocol import load_config, pack_text, run_one

OUTPUT = Path(__file__).resolve().parent / "results"
SEED = 2027


def schedule(cfg, mode):
    if mode not in ("pilot", "production"):
        raise ValueError("Unknown run mode")
    rng = random.Random(SEED)
    for block in range(1, 1 + (1 if mode == "pilot" else cfg["repetitions"])):
        cells = [(m, e) for m in sorted(cfg["assignments"]) for e in sorted(cfg["evidence"])]
        rng.shuffle(cells)
        for m, e in cells:
            yield f"{mode}-B{block:02}-{m}-{e}", m, e


def pending_runs(cfg, mode, assignment=None, condition=None, output=OUTPUT):
    for cell in schedule(cfg, mode):
        rid, m, e = cell
        if (assignment and m != assignment) or (condition and e != condition):
            continue
        path = output / f"{rid}.json"
        status = json.loads(path.read_text(encoding="utf-8"))["status"] if path.exists() else "new"
        if status != "complete":
            yield cell, status


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def compact(call):
    # Templates and content live once in the study snapshot and transcript.
    row = {k: call[k] for k in ("call_id", "created_at", "agent", "phase", "status",
           "duration_ms", "response_id", "request_id", "stop_reason") if k in call}
    row["usage"] = {k: v for k, v in call["usage"].items() if k != "raw"}
    params = call.get("parameters", {})
    row["parameters"] = {k: v for k, v in params.items()
                         if k not in ("response_format", "response_json_schema", "output_config")}
    if "effort" in params.get("output_config", {}):
        row["parameters"]["effort"] = params["output_config"]["effort"]
    row["prompt_hash"] = digest([call["system_prompt"], call["prompt"]])
    return row


def save(path, record):
    tmp = path.with_suffix(".tmp")
    data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def snapshot(cfg, assignment, evidence):
    families = cfg["assignments"][assignment]
    return dict(version=cfg["study_version"], families=families,
                models={role: cfg["models"][p] for role, p in families.items()},
                effort=cfg["effort"], topic=cfg["topic"], evidence=evidence,
                roles=cfg["roles"], criteria=cfg["criteria"], prompts=cfg["prompts"])


def execute(folder, mode, cell, cfg, packs, *, retry=False, client=None, progress=None):
    rid, assignment, condition = cell
    path = folder / f"{rid}.json"
    setup = snapshot(cfg, assignment, packs[condition])
    fingerprint = digest([cfg, packs])
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["run_id"], record["mode"], record["study_hash"], record["setup"]) != (
                rid, mode, fingerprint, setup):
            raise ValueError(f"{rid} differs from the current study. Check saved inputs before continuing.")
        if record["status"] == "complete":
            return "skipped"
        if record["status"] == "failed" and not retry:
            raise ValueError(f"{rid} failed previously. Inspect the JSON before using --retry.")
    else:
        record = dict(run_id=rid, mode=mode, assignment=assignment, condition=condition,
                      seed=SEED, study_hash=fingerprint, setup=setup,
                      transcript=dict(statements={}, reviews=[], brief=""), calls=[], failures=[])
    provider = setup["families"]["panel_writer"]
    if client is None and not os.getenv(API_KEY_ENV_VARS[provider]):
        raise ValueError(f"Missing {API_KEY_ENV_VARS[provider]}")
    record["status"] = "running"
    previous = record["calls"][:]

    def checkpoint(calls):
        record["calls"] = previous + [compact(c) for c in calls]
        usage = aggregate_model_usage([dict(c, provider=provider, model=setup["models"]["panel_writer"])
                                       for c in record["calls"]])
        record["usage"] = usage[0] if usage else None
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        save(path, record)
        if progress and calls and record["status"] == "running":
            progress(rid, calls[-1]["phase"], calls[-1]["agent"])

    checkpoint([])
    with collect_calls() as calls:
        try:
            run_one(assignment, condition, client=client, cfg=cfg, evidence=packs[condition],
                    state=record["transcript"], checkpoint=checkpoint, call_records=calls)
        except (Exception, KeyboardInterrupt) as exc:
            record["status"] = "failed"
            failure = {"type": type(exc).__name__, "at": datetime.now(timezone.utc).isoformat()}
            if calls:
                last = calls[-1]
                failure["call_id"] = last["call_id"]
                if last["status"] == "success" and isinstance(exc, ValueError):
                    last["status"] = "invalid"
                    failure["invalid_output"] = last["response"]
            # Avoid storing provider exception bodies that may echo credentials.
            if isinstance(exc, ValueError) and not (calls and calls[-1]["status"] == "error"):
                failure["reason"] = str(exc)[:240]
            record["failures"].append(failure)
            checkpoint(calls)
            raise
        record["status"] = "complete"
        checkpoint(calls)
    return "over limit" if record["transcript"]["brief_over_limit"] else "complete"


def run_batch(mode, *, assignment=None, condition=None, limit=None, live=False, retry=False,
              output=OUTPUT, client=None, progress=None, expected_ids=None):
    cfg = load_config()
    if set(cfg["evidence"]) != {"E0", "E1", "E2"} or cfg["repetitions"] != 10:
        raise ValueError("Expected three evidence conditions and ten repetitions")
    packs = {key: pack_text(cfg, key) for key in cfg["evidence"]}
    if packs["E0"] or not packs["E1"] or not packs["E2"] or packs["E1"] == packs["E2"]:
        raise ValueError("Invalid evidence conditions")
    folder = output
    if limit is not None and limit < 1:
        raise ValueError("Select at least one run")
    if not live:
        print("Preview only. No API calls or files written.")
        pending = list(pending_runs(cfg, mode, assignment, condition, folder))[:limit]
        for (rid, m, _), status in pending:
            print(rid, cfg["assignments"][m]["panel_writer"], status)
        if not pending:
            print("All matching runs complete.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".running"
    try:
        handle = lock.open("x")
    except FileExistsError:
        raise RuntimeError(f"Batch locked. Verify no runner is active before removing {lock}") from None
    try:
        with handle:
            handle.write(str(os.getpid()))
        expected = digest([cfg, packs])
        for path in folder.glob(f"{mode}-B*-M*-E*.json"):
            if json.loads(path.read_text(encoding="utf-8")).get("study_hash") != expected:
                raise ValueError(f"Study inputs changed since {path.name}. Check saved inputs before continuing.")
        pending = list(pending_runs(cfg, mode, assignment, condition, folder))[:limit]
        if expected_ids is not None and expected_ids != [cell[0] for cell, _ in pending]:
            raise ValueError("The run selection changed. Refresh the preview before starting.")
        for cell, _ in pending:
            status = execute(folder, mode, cell, cfg, packs, retry=retry, client=client,
                             progress=progress or (lambda *args: print(*args, flush=True)))
            print(cell[0], status, flush=True)
        return [cell[0] for cell, _ in pending]
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "production"])
    parser.add_argument("--assignment", choices=[f"M{i}" for i in range(1, 7)])
    parser.add_argument("--condition", choices=["E0", "E1", "E2"])
    parser.add_argument("--limit", type=int, help="Maximum new or resumed runs")
    parser.add_argument("--live", action="store_true", help="Enable paid generation")
    parser.add_argument("--retry", action="store_true", help="Continue failed runs from the last accepted call")
    args = parser.parse_args()
    if args.live:
        load_dotenv(ROOT / ".env")
    run_batch(**vars(args))


if __name__ == "__main__":
    main()
