"""ACL generation and optional measurement. Preview by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from core.llm.call_log import collect_calls
from core.llm.providers import API_KEY_ENV_VARS
from core.llm.usage import aggregate_model_usage
from experiments.acl.runner.protocol import REVISION, load_config, pack_text, run_one, validate_reviews

STUDY_DIR = Path(__file__).resolve().parents[1]
SEED = 2027


def runs_dir(mode):
    if mode not in ("pilot", "production"):
        raise ValueError("Unknown run mode")
    return STUDY_DIR / mode / "runs"


def run_dir(root, rid):
    """Resolve a scheduled run relative to its mode's runs directory."""
    mode, block, *_ = rid.split("-")
    if mode == "pilot":
        return root
    if mode != "production" or len(block) != 3 or not block.startswith("B") or not block[1:].isdigit():
        raise ValueError(f"Invalid run ID: {rid}")
    return root / block


def run_files(root, mode, pattern):
    return root.glob(("B[0-9][0-9]/" if mode == "production" else "") + mode + "-" + pattern)


def analysis_dir(folder):
    # Explicit scratch directories can hold both inputs and outputs in offline tests.
    return folder.with_name("analysis") if folder.name == "runs" else folder


def schedule(cfg, mode, rounds=1):
    if rounds not in (1, 2):
        raise ValueError("Choose one or two contribution rounds")
    if mode not in ("pilot", "production"):
        raise ValueError("Unknown run mode")
    rng = random.Random(SEED)
    for block in range(1, 1 + (1 if mode == "pilot" else cfg["repetitions"])):
        cells = [(m, e) for m in sorted(cfg["assignments"]) for e in sorted(cfg["evidence"])]
        rng.shuffle(cells)
        for m, e in cells:
            suffix = "-R2" if rounds == 2 else ""
            yield f"{mode}-B{block:02}-{m}-{e}{suffix}", m, e


def pending_runs(cfg, mode, assignment=None, condition=None, output=None, rounds=1, fresh=False, measure=False,
                 reverse_judges=False):
    output = output or runs_dir(mode)
    if reverse_judges:
        if rounds != "both" or fresh:
            raise ValueError("Use --reverse-judges with --rounds both and without --fresh")
        from experiments.acl.runner.reverse_judges import pending_reversed
        yield from pending_reversed(cfg, mode, output, assignment, condition)
        return
    def matches(m):
        return m in ("M1", "M3", "M5") if assignment == "grid" else not assignment or assignment == m

    if fresh and rounds != 2:
        raise ValueError("--fresh applies only to two rounds")
    if rounds == "both":
        # Schedule a pair as one unit, including an unfinished judge step on either side.
        first = dict(pending_runs(cfg, mode, assignment, condition, output, 1, measure=measure))
        second = dict(pending_runs(cfg, mode, assignment, condition, output, 2, measure=measure))
        for cell in schedule(cfg, mode):
            rid, m, e = cell
            other = (rid + "-R2", m, e)
            if not matches(m) or (condition and e != condition):
                continue
            path = run_dir(output, rid) / f"{rid}-R2.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8"))["setup"].get("paired_with") != rid:
                raise ValueError(f"Standalone run {rid}-R2 occupies the paired slot. Archive its transcript and measurement first.")
            statuses = [jobs[k] for jobs, k in ((first, cell), (second, other)) if k in jobs]
            if statuses:
                yield cell, "failed" if "failed" in statuses else statuses[0]
        return
    for cell in schedule(cfg, mode, rounds):
        rid, m, e = cell
        if not matches(m) or (condition and e != condition):
            continue
        path = run_dir(output, rid) / f"{rid}.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if record and record.get("reused_from"):
            continue
        status = record["status"] if record else "new"
        if status == "complete" and measure:
            if rounds == 2 and bool(record["setup"].get("paired_with")) == fresh:
                continue
            companion = path.parent / f"{rid}-measurement.json"
            if not companion.exists():
                yield cell, "measurement"
            else:
                saved = json.loads(companion.read_text(encoding="utf-8"))
                if saved["status"] != "complete":
                    yield cell, saved["status"]
        elif status != "complete":
            if rounds == 2 and not fresh:
                base = path.parent / (rid.removesuffix("-R2") + ".json")
                if not base.exists() or json.loads(base.read_text(encoding="utf-8"))["status"] != "complete":
                    continue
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


def replace_output(tmp, path):
    # Background file readers on Windows can briefly block an atomic rename.
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(delay)
    tmp.replace(path)


def save(path, record):
    tmp = path.with_suffix(".tmp")
    data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data + "\n")
        f.flush()
        os.fsync(f.fileno())
    replace_output(tmp, path)


def snapshot(cfg, assignment, evidence):
    families = cfg["assignments"][assignment]
    return dict(version=cfg["study_version"], word_limits=cfg["word_limits"], families=families,
                models={role: cfg["models"][p] for role, p in families.items()},
                effort=cfg["effort"], topic=cfg["topic"], evidence=evidence,
                roles=cfg["roles"], criteria=cfg["criteria"], prompts=cfg["prompts"])


def execute(folder, mode, cell, cfg, packs, *, retry=False, client=None, progress=None,
            rounds=1, fresh=False, panel_workers=1):
    rid, assignment, condition = cell
    folder = run_dir(folder, rid)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rid}.json"
    setup = snapshot(cfg, assignment, packs[condition])
    fingerprint = digest([cfg, packs])
    base = None
    if rounds == 2:
        if not fresh:
            base_id = rid.removesuffix("-R2")
            base = json.loads((folder / (base_id + ".json")).read_text(encoding="utf-8"))
            if (base["status"], base["run_id"], base["setup"], base["study_hash"]) != (
                    "complete", base_id, setup, fingerprint):
                raise ValueError("Incompatible one-round source")
            opening = base["transcript"]
            names = {r["name"] for r in cfg["roles"]}
            if set(opening["statements"]) != names or len(opening["reviews"]) != 20:
                raise ValueError("Incomplete one-round source")
            for name in names:
                rows = [r for r in opening["reviews"] if r["reviewer"] == name]
                validate_reviews({"reviews": rows}, name, names - {name}, cfg["criteria"])
        setup = dict(setup, rounds=2, prompts=dict(setup["prompts"], revision=REVISION),
                     paired_with=base["run_id"] if base else None,
                     source_hash=digest(base) if base else None)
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
        if base:
            record["transcript"].update(statements=opening["statements"], reviews=opening["reviews"])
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
                    state=record["transcript"], checkpoint=checkpoint, call_records=calls, rounds=rounds, panel_workers=panel_workers)
        except (Exception, KeyboardInterrupt) as exc:
            record["status"] = "failed"
            failure = {"type": type(exc).__name__, "at": datetime.now(timezone.utc).isoformat()}
            if calls:
                last = calls[-1]
                failure["call_id"] = last["call_id"]
                if last["status"] in ("success", "invalid") and isinstance(exc, ValueError):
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


def run_batch(mode, *, assignment=None, condition=None, limit=None, live=False, retry=False, rounds=1, fresh=False,
              output=None, client=None, progress=None, expected_ids=None, measure=False, workers=4, panel_workers=1,
              reverse_judges=False, block=None):
    measure = measure or rounds == "both"
    cfg = load_config()
    if set(cfg["evidence"]) != {"E0", "E1", "E2"} or cfg["repetitions"] != 10:
        raise ValueError("Expected three evidence conditions and ten repetitions")
    packs = {key: pack_text(cfg, key) for key in cfg["evidence"]}
    if packs["E0"] or not packs["E1"] or not packs["E2"] or packs["E1"] == packs["E2"]:
        raise ValueError("Invalid evidence conditions")
    folder = output or runs_dir(mode)
    if limit is not None and limit < 1:
        raise ValueError("Select at least one run")
    if block is not None and (mode != "production" or not 1 <= block <= cfg["repetitions"]):
        raise ValueError("Select a production block between 1 and 10")

    def selection():
        jobs = pending_runs(cfg, mode, assignment, condition, folder, rounds, fresh, measure, reverse_judges)
        return [(cell, status) for cell, status in jobs
                if block is None or cell[0].split("-")[1] == f"B{block:02}"][:limit]

    if not live:
        print("Preview only. No API calls or files written.")
        if reverse_judges:
            print("Judge calls only. Reuses both transcripts and briefs.")
        elif measure:
            print("Includes both judges and any required paired baseline measurement.")
        pending = selection()
        for (rid, m, _), status in pending:
            print(rid, cfg["assignments"][m], status)
        if not pending:
            print("No pending runs. Paired revisions require a completed one-round source.")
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
        for path in run_files(folder, mode, "B[0-9][0-9]-M[1-6]-E[0-2].json"):
            if json.loads(path.read_text(encoding="utf-8")).get("study_hash") != expected:
                raise ValueError(f"Study inputs changed since {path.name}. Check saved inputs before continuing.")
        pending = selection()
        if not pending:
            print("No pending runs. Paired revisions require a completed one-round source.")
        if expected_ids is not None and expected_ids != [cell[0] for cell, _ in pending]:
            raise ValueError("The run selection changed. Refresh the preview before starting.")
        for cell, _ in pending:
            rid, m, _condition = cell
            if measure:
                from experiments.acl.runner.measure_batch import run as score
                for role, family in cfg["assignments"][m].items():
                    if reverse_judges and role == "panel_writer":
                        continue
                    key = API_KEY_ENV_VARS[family]
                    if not os.getenv(key):
                        raise ValueError(f"Missing {key}")
            stages = (1, 2) if rounds == "both" else (rounds,)
            if reverse_judges:
                from experiments.acl.runner.reverse_judges import plan
                plan(folder, cell, cfg, expected, write=True)
                print(rid, "Reusing both briefs", flush=True)
            for stage in (() if reverse_judges else stages):
                current = (rid + "-R2", m, _condition) if rounds == "both" and stage == 2 else cell
                status = execute(folder, mode, current, cfg, packs, retry=retry, client=client,
                                 rounds=stage, fresh=fresh, panel_workers=panel_workers,
                                 progress=progress or (lambda *args: print(*args, flush=True)))
                print(current[0], status, flush=True)
            if measure:
                if rounds == 2 and not fresh:
                    score(mode, live=True, retry=retry, workers=workers, folder=folder, run_id=rid.removesuffix("-R2"))
                for stage in stages:
                    target = rid + "-R2" if stage == 2 and rounds == "both" else rid
                    score(mode, live=True, retry=retry, workers=workers, folder=folder, run_id=target, rounds=stage)
                    if reverse_judges and progress:
                        progress(target, "measurement", stage)
        return [cell[0] for cell, _ in pending]
    finally:
        lock.unlink(missing_ok=True)


def run_both_orders(mode, **opts):
    """Only use the independent grid for generation. Do not fill reversed slots with new debates."""
    folder = opts.get("output") or runs_dir(mode)
    for rid, assignment, evidence in schedule(load_config(), mode):
        if opts.get("block") and rid.split("-")[1] != f"B{opts['block']:02}":
            continue
        if assignment in ("M1", "M3", "M5") or (opts.get("condition") and opts["condition"] != evidence):
            continue
        for suffix in ("", "-R2"):
            path = run_dir(folder, rid) / f"{rid}{suffix}.json"
            if path.exists() and not json.loads(path.read_text(encoding="utf-8")).get("reused_from"):
                raise ValueError(f"Independent run occupies reversed slot {path.name}")
    common = dict(opts, rounds="both", assignment="grid", reverse_judges=False)
    run_batch(mode, **common)
    if not opts.get("live"):
        print("Then M2/M4/M6 will rescore the same deliberations in the selected block(s).")
    common.update(assignment=None, reverse_judges=True)
    run_batch(mode, **common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "production"])
    parser.add_argument("--rounds", type=lambda x: x if x == "both" else int(x), choices=[1, 2, "both"], default=1)
    parser.add_argument("--block", type=int, choices=range(1, 11), help="Restrict production to this repetition, including on retry")
    parser.add_argument("--both-orders", action="store_true", help="Run grid then reverse judges on the same paired texts")
    parser.add_argument("--reverse-judges", action="store_true",
                        help="Score saved M1/M3/M5 pairs under M2/M4/M6 without generation")
    parser.add_argument("--measure", action="store_true",
                        help="Run both judges after generation, including any unmeasured paired baseline")
    parser.add_argument("--fresh", action="store_true", help="Generate both rounds from scratch instead of reusing a completed opening")
    parser.add_argument("--assignment", choices=["grid"] + [f"M{i}" for i in range(1, 7)],
                        help="grid selects M1, M3 and M5 for the original judge order")
    parser.add_argument("--condition", choices=["E0", "E1", "E2"])
    parser.add_argument("--panel-workers", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--limit", type=int, help="Maximum new or resumed runs")
    parser.add_argument("--live", action="store_true", help="Enable paid calls")
    parser.add_argument("--retry", action="store_true", help="Continue failed runs from the last accepted call")
    args = parser.parse_args()
    if args.live:
        load_dotenv(ROOT / ".env")
    opts = vars(args).copy()
    both = opts.pop("both_orders")
    if both and (args.rounds != "both" or args.assignment or args.reverse_judges or args.limit or args.fresh):
        parser.error("--both-orders requires --rounds both and excludes --assignment, --reverse-judges, --limit and --fresh")
    if both:
        run_both_orders(**opts)
    else:
        run_batch(**opts)


if __name__ == "__main__":
    main()
