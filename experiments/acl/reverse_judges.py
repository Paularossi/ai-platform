"""Build judge-only evaluation records without generating or editing deliberations."""
from .acl_batch import digest, run_dir, save, schedule
from .measure_batch import check_run, protocol_hash, read
from .measurement import require
from .protocol import pack_text

ORIGINAL = {"M2": "M1", "M4": "M3", "M6": "M5"}


def reversed_pair(folder, cell, cfg, fingerprint):
    rid, assignment, evidence = cell
    source_m = ORIGINAL[assignment]
    parent = rid.replace(f"-{assignment}-", f"-{source_m}-")
    families = cfg["assignments"][assignment]
    old = cfg["assignments"][source_m]
    require(families == dict(panel_writer=old["panel_writer"], judge_a=old["judge_b"],
                             judge_b=old["judge_a"]), "Invalid judge permutation")
    sources = []
    for suffix in ("", "-R2"):
        path = run_dir(folder, parent) / f"{parent}{suffix}.json"
        if not path.exists():
            return None
        original = read(path)
        if original["status"] != "complete":
            return None
        check_run(original, (parent + suffix, source_m, evidence), cfg)
        require(original["study_hash"] == fingerprint and not original.get("reused_from"),
                f"{parent}: unexpected study or reused source")
        sources.append(original)
    first, second = sources
    require(second["setup"].get("paired_with") == parent and second["setup"]["source_hash"] == digest(first)
            and all(first["transcript"][k] == second["transcript"][k] for k in ("statements", "reviews")),
            f"{parent}: expected matching paired deliberations")
    targets = []
    for suffix, original in zip(("", "-R2"), sources):
        setup = dict(original["setup"], families=families,
                     models={role: cfg["models"][family] for role, family in families.items()})
        if suffix:
            setup.update(paired_with=rid, source_hash=digest(targets[0]))
        targets.append(dict(run_id=rid + suffix, mode=original["mode"], status="complete",
                            assignment=assignment, condition=evidence, study_hash=fingerprint,
                            reused_from=original["run_id"], reused_hash=digest(original),
                            setup=setup, transcript=original["transcript"], calls=[], failures=[], usage=None))
    return targets


def validate_reuse(folder, record, cfg):
    if not record.get("reused_from"):
        return
    rid = record["run_id"].removesuffix("-R2")
    cell = rid, record["assignment"], record["condition"]
    pair = reversed_pair(folder, cell, cfg, record["study_hash"])
    require(pair and record == pair[int(record["run_id"] != rid)], f"{rid}: reused transcript mismatch")


def plan(folder, cell, cfg, fingerprint, *, write=False):
    rid = cell[0]
    pair = reversed_pair(folder, cell, cfg, fingerprint)
    if not pair:
        require(not write, f"{rid}: source pair missing or incomplete")
        return None
    statuses = []
    missing = []
    baseline = None
    for target in pair:
        name = target["run_id"]
        path = run_dir(folder, name) / f"{name}.json"
        if path.exists():
            require(read(path) == target, f"{name}: occupied by an independent or incompatible run")
        else:
            missing.append((path, target))
        companion = path.parent / f"{name}-measurement.json"
        if not companion.exists():
            statuses.append("pending")
            continue
        result = read(companion)
        require(result["run_id"] == name and result["source_hash"] == digest(target)
                and result["protocol_hash"] == protocol_hash(), f"{name}: incompatible measurement")
        if name == rid:
            baseline = result
        else:
            require(baseline and baseline["status"] == "complete"
                    and result.get("parent_measurement_hash") == digest(baseline),
                    f"{name}: incompatible opening inventory")
        statuses.append(result["status"])
    if write:
        for path, target in missing:
            save(path, target)
    if "failed" in statuses:
        return "failed"
    if missing or any(status != "complete" for status in statuses):
        return "reuse " + pair[0]["reused_from"]
    return None


def pending_reversed(cfg, mode, folder, assignment=None, condition=None):
    require(assignment is None or assignment in ORIGINAL, "Select M2, M4 or M6 as the reversed assignment")
    fingerprint = digest([cfg, {key: pack_text(cfg, key) for key in cfg["evidence"]}])
    for cell in schedule(cfg, mode):
        _, m, e = cell
        if m not in ORIGINAL or (assignment and m != assignment) or (condition and condition != e):
            continue
        status = plan(folder, cell, cfg, fingerprint)
        if status:
            yield cell, status
