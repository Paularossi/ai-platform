"""Reproducible ACL measurement jobs. Preview by default, paid calls require --live."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from threading import Lock, local

ROOT = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from core.llm.call_log import collect_calls
from experiments.acl.runner.execution import invoke_with_retry
from core.llm.providers import API_KEY_ENV_VARS, get_provider
from core.llm.usage import aggregate_model_usage
from experiments.acl.runner.acl_batch import analysis_dir, run_dir, run_files, runs_dir, replace_output, compact, digest, save, schedule
from experiments.acl.runner.measurement import (CHUNK, PROMPTS, SCHEMAS, VERSION, RetryableResponseError, measure, require, revision_metrics, refresh_quotes,
                                         validate_shape)
from experiments.acl.runner.protocol import encode, load_config, validate_reviews


VALIDATION_RETRIES = 2


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_run(record, cell, cfg):
    rid, m, e = cell
    require(record["status"] == "complete", f"{rid} is incomplete")
    require((record["run_id"], record["assignment"], record["condition"], record["mode"]) ==
            (rid, m, e, rid.split("-")[0]), "Mismatched run metadata")
    setup = record["setup"]
    families = cfg["assignments"][m]
    require(setup["families"] == families and setup["effort"] == "medium", "Unexpected family or effort")
    require(setup["models"] == {k: cfg["models"][v] for k, v in families.items()}, "Model mismatch")
    roles = {row["name"] for row in cfg["roles"]}
    t = record["transcript"]
    require(setup["roles"] == cfg["roles"] and set(t["statements"]) == roles and
            len(roles) == 5 and len(t["reviews"]) == 20 and t["brief"].strip(), "Incomplete transcript")
    if rid.endswith("-R2"):
        require(set(t.get("revisions", {})) == roles, "Incomplete revisions")
        for text in t["revisions"].values():
            require(text.splitlines()[0].strip() in ("Action: pilot", "Action: launch", "Action: defer")
                    and len(text.splitlines()) > 1, "Invalid revised statement")
    else:
        require("revisions" not in t, "Unexpected revisions")
    for role, text in t["statements"].items():
        require(text.splitlines()[0].strip() in ("Action: pilot", "Action: launch", "Action: defer")
                and len(text.splitlines()) > 1, "Invalid opening statement")
        rows = [row for row in t["reviews"] if row["reviewer"] == role]
        validate_reviews({"reviews": rows}, role, roles - {role}, cfg["criteria"])


def protocol_hash():
    return digest([VERSION, CHUNK, PROMPTS, SCHEMAS])


def paired_measurement(folder, source):
    parent = source["setup"].get("paired_with")
    if not parent:
        return None
    require(source["run_id"] == parent + "-R2", "Unexpected parent ID")
    original = read(folder / f"{parent}.json")
    path = folder / f"{parent}-measurement.json"
    require(path.exists(), f"Measure {parent} first to share the opening inventory")
    result = read(path)
    require(result["status"] == "complete" and result["protocol_hash"] == protocol_hash()
            and result["source_hash"] == digest(original) == source["setup"]["source_hash"]
            and all(original["transcript"][k] == source["transcript"][k] for k in ("statements", "reviews")),
            "Paired source or measurement mismatch")
    return result


def process(path, source, *, retry=False, provider_for=get_provider, workers=1):
    setup = source["setup"]
    baseline = paired_measurement(path.parent, source)
    identity = dict(run_id=source["run_id"], source_hash=digest(source),
                    protocol_hash=protocol_hash(), version=VERSION,
                    assignment=source["assignment"], condition=source["condition"],
                    models=setup["models"], effort="medium")
    if source.get("reused_from"):
        identity.update(reused_from=source["reused_from"], reused_hash=source["reused_hash"])
    if baseline:
        identity.update(parent_measurement_hash=digest(baseline), paired_with=baseline["run_id"])
    if path.exists():
        out = read(path)
        require(all(out.get(k) == v for k, v in identity.items()), "Source or coding protocol changed")
        if out["status"] == "complete":
            return out
        require(retry or out["status"] != "failed", "Use --retry after inspecting the failed step")
    else:
        out = dict(identity, calls=[], failures=[], steps={})

    lock = Lock()
    clients = local()
    def provider(family):
        if workers == 1 or provider_for is not get_provider:
            return provider_for(family)
        # The platform registry holds mutable last-response and usage fields.
        if not hasattr(clients, "by_family"):
            clients.by_family = {}
        if family not in clients.by_family:
            clients.by_family[family] = type(get_provider(family))()
        return clients.by_family[family]

    def ask(judge, task, offset, payload, validate):
        key = f"{judge}.{task}.{offset}"
        signature = digest(payload)
        with lock:
            if out["status"] == "failed":
                raise RuntimeError("Measurement stopped after a failed call")
            step = out["steps"].get(key)
        if step is not None:
            require(signature == step["input_hash"], "Cached input mismatch")
            return step["response"]
        if retry and task in ("inventory", "verify") and out["failures"]:
            last = out["failures"][-1]
            reason = last.get("reason", "")
            if last["step"] == key and (reason == "Missing or duplicate origins"
                                        or reason.startswith("Unverified origin quote for item ")):
                try:
                    recovered = json.loads(last["response"])
                    validate_shape(recovered, SCHEMAS[task])
                    validate(recovered)
                except (KeyError, TypeError, ValueError):
                    pass  # Still invalid. Request a new inventory on this explicit retry.
                else:
                    out["steps"][key] = dict(input_hash=signature, response=recovered)
                    out["recovered_" + task] = True
                    save(path, out)
                    print(source["run_id"], key, "reused validated response", flush=True)
                    return recovered
        family = setup["families"][judge]
        print(source["run_id"], key, flush=True)
        for attempt in range(VALIDATION_RETRIES + 1):
            if attempt:
                with lock:
                    if out["status"] == "failed":
                        raise RuntimeError("Measurement stopped after a failed call")
            failure = None
            repeat = False
            with collect_calls() as calls:
                try:
                    response = invoke_with_retry(provider(family), "complete_structured", judge, task,
                                      model=setup["models"][judge], effort="medium",
                                      system_prompt=PROMPTS["common"] + " " + PROMPTS[task],
                                      user_message=encode(payload), schema=SCHEMAS[task])
                    validate_shape(response, SCHEMAS[task])
                    validate(response)
                except (Exception, KeyboardInterrupt) as exc:
                    repeat = isinstance(exc, RetryableResponseError) and attempt < VALIDATION_RETRIES
                    failure = dict(step=key, error=type(exc).__name__, attempt=attempt + 1,
                                   automatic_retry=repeat, input_hash=signature)
                    if calls and calls[-1]["status"] == "success":
                        failure.update(reason=str(exc)[:240], response=calls[-1]["response"],
                                       call_id=calls[-1]["call_id"])
                        calls[-1]["status"] = "invalid"
                    if not repeat:
                        raise
                finally:
                    with lock:
                        if failure:
                            if not repeat:
                                out["status"] = "failed"
                            out["failures"].append(failure)
                        else:
                            out["steps"][key] = {"input_hash": signature, "response": response}
                        for call in calls:
                            out["calls"].append(dict(compact(call), step=key, provider=family, model=call["model"]))
                        out["usage"] = aggregate_model_usage(out["calls"])
                        save(path, out)
            if not repeat:
                return response
            print(source["run_id"], key, failure["error"], f"Retrying {attempt+1}/{VALIDATION_RETRIES}", flush=True)

    out["status"] = "running"
    result = measure(source, ask, baseline, workers=workers)
    if "revisions" in source["transcript"]:
        before = source["transcript"]["statements"]
        after = source["transcript"]["revisions"]
        actions = [v.splitlines()[0].strip() for v in after.values()]
        result["revised_action_agreement"] = max(actions.count(a) for a in actions) / len(actions)
        result["action_changes"] = sum(before[k].splitlines()[0].strip() != after[k].splitlines()[0].strip()
                                       for k in before)
    out.update(result, status="complete")
    del out["steps"]
    save(path, out)
    return out


def summary_row(out):
    row = {k: out[k] for k in ("run_id", "assignment", "condition", "action_agreement", "protocol_hash")}
    row.update(out["models"])
    row["deliberation"] = out.get("reused_from", out["run_id"]).removesuffix("-R2")
    row["reused_from"] = out.get("reused_from")
    row.update(rounds=2 if out["run_id"].endswith("-R2") else 1, paired_with=out.get("paired_with"),
               revised_action_agreement=out.get("revised_action_agreement"), action_changes=out.get("action_changes"))
    row["mode"] = out["run_id"].split("-")[0]
    stats = out["metrics"]
    row.update(inventory=len(out["inventory"]), universal=len(stats["universal"]),
               disputed=sum(not r["valid"] for r in out["verification"]["checks"]),
               missing=len(out["verification"]["missing"]))
    for group in ("judge_a", "judge_b", "agreed"):
        for k, value in stats[group].items():
            if not isinstance(value, dict):
                row[f"{group}_{k}"] = value
        for k, value in stats[group]["counts"].items():
            row[f"{group}_count_{k}"] = value
    for task, values in stats["agreement"].items():
        row.update({f"{task}_{k}": v for k, v in values.items()})
    for name, labels in out["labels"].items():
        row[f"{name}_recoded"] = sum(bool(r["recode"]) for rows in labels.values() for r in rows.values())
    row["primary_engagement"] = out.get("primary_engagement", "review")
    row["analysis"] = "r2_combined" if row["rounds"] == 2 else "r1_reviews"
    return row


def summary(folder):
    rows = []
    paths = (path for mode in ("pilot", "production")
             for path in run_files(folder, mode, "B*-M*-E*-measurement.json"))
    for path in sorted(paths):
        out = read(path)
        if out["status"] == "complete" and out["protocol_hash"] == protocol_hash():
            original = path.parent / (out["run_id"] + ".json")
            source = read(original) if original.exists() else None
            if source and digest(source) == out["source_hash"]:
                refresh_quotes(out, source["transcript"])
                if "revisions" in source["transcript"] and out.get("primary_engagement") != "combined":
                    revision_metrics(out)
                rows.append(summary_row(out))
    if rows:
        dest = analysis_dir(folder)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "measurement_summary.csv"
        with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        replace_output(path.with_suffix(".tmp"), path)


def run(mode, *, live=False, retry=False, limit=None, run_id=None, folder=None, rounds=1,
        provider_for=get_provider, workers=1):
    folder = folder or runs_dir(mode)
    cfg = load_config()
    require(limit is None or limit > 0, "Limit must be positive")
    selected = []
    for cell in schedule(cfg, mode, rounds):
        rid = cell[0]
        source = run_dir(folder, rid) / f"{rid}.json"
        if not source.exists() or (run_id and run_id != rid):
            continue
        record = read(source)
        if record["status"] != "complete":
            print(rid, "incomplete, skipped")
            continue
        check_run(record, cell, cfg)
        if record.get("reused_from"):
            from experiments.acl.runner.reverse_judges import validate_reuse
            validate_reuse(folder, record, cfg)
        if rounds == 2:
            require(set(record["transcript"].get("revisions", {})) == set(record["transcript"]["statements"]),
                    "Incomplete revisions")
            paired_measurement(source.parent, record)
        path = source.parent / f"{rid}-measurement.json"
        if path.exists():
            cached = read(path)
            require(cached["source_hash"] == digest(record) and cached["protocol_hash"] == protocol_hash(),
                    f"{rid} source or protocol changed. Preserve prior results before remeasurement.")
            if cached["status"] == "complete":
                print(rid, "already measured")
                continue
        print(rid, "A", record["setup"]["models"]["judge_a"], "B", record["setup"]["models"]["judge_b"])
        selected.append((source, path, cell))
        if len(selected) == limit:
            break
    if not live or not selected:
        if live and not selected:
            summary(folder)
        print(len(selected), "pending. No calls made.")
        return
    lock = folder / ".measuring"
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        for source, path, cell in selected:
            record = read(source)
            check_run(record, cell, cfg)
            if provider_for is get_provider:
                for key in ("judge_a", "judge_b"):
                    env = API_KEY_ENV_VARS[record["setup"]["families"][key]]
                    require(os.getenv(env), "Missing " + env)
            result = process(path, record, retry=retry, provider_for=provider_for, workers=workers)
            print(cell[0], "complete. Judge A loss", result["metrics"]["judge_a"]["loss"])
            summary(folder)
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "production", "selftest"])
    parser.add_argument("--live", action="store_true", help="Allow paid judge calls")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--rounds", type=int, choices=[1, 2], default=1)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--provider", choices=["OpenAI", "Anthropic", "Google"])
    args = parser.parse_args()
    if args.live:
        load_dotenv(ROOT / ".env")
    if args.mode == "selftest":
        from experiments.acl.runner.measurement_checks import selftest
        if args.run_id or args.limit or args.retry:
            parser.error("Selftest accepts --provider and --live only")
        selftest(args.provider, args.live)
    else:
        if args.provider:
            parser.error("Judge assignments are fixed by the run")
        run(args.mode, live=args.live, retry=args.retry, run_id=args.run_id, limit=args.limit, rounds=args.rounds, workers=args.workers)


if __name__ == "__main__":
    main()
