"""Summarize paired deliberations from local JSON records."""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.acl.runner.acl_batch import analysis_dir, run_dir, runs_dir, replace_output, digest, schedule
from experiments.acl.runner.measure_batch import check_run, protocol_hash, read
from experiments.acl.runner.measurement import metrics, require, revision_metrics, refresh_quotes
from experiments.acl.runner.protocol import load_config, pack_text
from experiments.acl.runner.reverse_judges import validate_reuse

RATES = ("loss", "engagement", "coverage", "attrition", "rho", "engaged_omission", "mandate_retention")
JUDGES = ("judge_a", "judge_b")
GRID = ("M1", "M3", "M5")


def load_pair(folder, cell, cfg, fingerprint):
    rid, m, e = cell
    files = [run_dir(folder, rid) / f"{rid}{suffix}.json" for suffix in
             ("", "-R2", "-measurement", "-R2-measurement")]
    if not any(p.exists() for p in files):
        return None, "not started"
    records = []
    for path in files:
        if not path.exists():
            return None, f"missing {path.name}"
        record = read(path)
        if record["status"] != "complete":
            return None, f'{path.name} {record["status"]}'
        records.append(record)
    first, second, a, b = records
    for source, result, suffix in ((first, a, ""), (second, b, "-R2")):
        check_run(source, (rid + suffix, m, e), cfg)
        require(source["study_hash"] == fingerprint, "Study inputs have changed")
        require(result["run_id"] == rid + suffix and result["source_hash"] == digest(source)
                and result["protocol_hash"] == protocol_hash(), "Stale or mismatched measurement")
    require(bool(first.get("reused_from")) == bool(second.get("reused_from")), "Mixed transcript sources")
    if first.get("reused_from"):
        for source in (first, second):
            validate_reuse(folder, source, cfg)
    if not second["setup"].get("paired_with"):
        return None, "standalone R2"
    require(second["setup"]["paired_with"] == b["paired_with"] == rid
            and second["setup"]["source_hash"] == digest(first)
            and b["parent_measurement_hash"] == digest(a), "Invalid paired source")
    require(all(first["transcript"][k] == second["transcript"][k] for k in ("statements", "reviews"))
            and a["inventory"] == b["inventory"]
            and all(a["labels"][j]["engagement"] == b["labels"][j]["engagement"] for j in JUDGES),
            "Different openings, reviews, labels or inventories")
    eligible = {k for k, item in a["inventory"].items() if item["eligible"]}
    for result in (a, b):
        for j in JUDGES:
            labels = result["labels"][j]
            require(set(labels["coverage"]) == set(a["inventory"]) and set(labels["engagement"]) == eligible,
                    "Incomplete coverage or engagement labels")
    return records, "complete"


def diagnostics(records):
    first, second, a, b = records
    t = second["transcript"]
    limits = second["setup"]["word_limits"]
    row = dict(openings=len(t["statements"]), inventory=len(a["inventory"]),
               universal=sum(not v["eligible"] for v in a["inventory"].values()),
               disputed=sum(not x["valid"] for x in a["verification"]["checks"]),
               missing=len(a["verification"]["missing"]),
               opening_action_agreement=a["action_agreement"],
               revised_action_agreement=b["revised_action_agreement"],
               action_changes=b["action_changes"])
    for stage, texts, limit in (
            ("r1", t["statements"].values(), "contribution"),
            ("r2", t["revisions"].values(), "contribution"),
            ("review", [r["justification"] for r in t["reviews"]], "review"),
            ("brief1", [first["transcript"]["brief"]], "writer"),
            ("brief2", [t["brief"]], "writer")):
        counts = [len(text.split()) for text in texts]
        row[stage + "_words_mean"] = fmean(counts)
        row[stage + "_over_limit"] = sum(n > limits[limit] for n in counts)
    return row


def analyse_pair(records, base, tables):
    first, second, a, b = records
    roles = list(first["transcript"]["statements"])
    refresh_quotes(a, first["transcript"])
    refresh_quotes(b, second["transcript"])
    revision_metrics(b)
    variants = {
        "r1_reviews": metrics(a["inventory"], a["labels"], roles),
        "r2_combined": b["metrics"],
        "r2_reviews": b["review_only_metrics"],
        "r2_revisions": b["revision_only_metrics"],
    }
    tables["diagnostics"].append({**base, **diagnostics(records)})
    for analysis, stats in variants.items():
        meta = dict(base, analysis=analysis)
        for judge in (*JUDGES, "agreed"):
            data = stats[judge]
            tables["runs"].append(dict(meta, judge=judge, eligible=data["eligible"],
                                       **{rate: data[rate] for rate in RATES}))
        if analysis in ("r1_reviews", "r2_combined"):
            for task, scores in stats["agreement"].items():
                tables["agreement"].append(dict(meta, task=task, **scores))
    for role, scores in variants["r1_reviews"]["judge_a"]["stakeholders"].items():
        tables["stakeholders"].append(dict(base, role=role, coverage=scores["coverage"]))


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            # Prevent quoted model text from becoming a spreadsheet formula.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
    replace_output(tmp, path)


def analyse(mode, folder=None, grid=False, paper=False):
    if paper:
        require(mode == "production" and not grid, "--paper requires production and both judge orders")
        from experiments.acl.analysis.report import collect_checks, paper_tables
        from experiments.acl.analysis.figures import render
    folder = folder or runs_dir(mode)
    cfg = load_config()
    fingerprint = digest([cfg, {key: pack_text(cfg, key) for key in cfg["evidence"]}])
    tables = defaultdict(list)
    if paper:
        tables["counts"] = Counter()
    cells = sorted(c for c in schedule(cfg, mode) if not grid or c[1] in GRID)
    for cell in cells:
        rid, m, e = cell
        families = cfg["assignments"][m]
        base = dict(pair=rid, block=rid.split("-")[1], assignment=m, condition=e,
                    panel=families["panel_writer"], model_a=families["judge_a"], model_b=families["judge_b"])
        try:
            records, status = load_pair(folder, cell, cfg, fingerprint)
            if records:
                parent = records[0].get("reused_from")
                base.update(deliberation=parent or rid, ordering="reversed" if parent else
                            ("original" if m in GRID else "independent"))
                analyse_pair(records, base, tables)
                if paper:
                    collect_checks(records, tables["counts"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{rid}: {exc}") from exc
        tables["status"].append(dict(base, status=status))
    count = len(tables["diagnostics"])
    print(f"{count}/{len(cells)} complete pairs. Only complete pairs enter the analysis.")
    if not count:
        raise ValueError("No complete pairs. No exports updated.")
    dest = analysis_dir(folder)
    if paper:
        require(count == len(cells), "Paper report requires all evaluations. No exports updated.")
        report = paper_tables(tables, cfg["repetitions"], runs_dir("pilot"))
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as temp:
            for name, rows in report.items():
                write_csv(Path(temp) / f"{name}.csv", rows)
            render(Path(temp))
            for path in Path(temp).iterdir():
                replace_output(path, dest / path.name)
        print(f"Saved four tables and two figures in {dest}")
        return

    prefix = mode + "_grid" if grid else mode
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "status"):
        write_csv(dest / f"{prefix}_{name}.csv", tables[name])
    print(f"Saved {prefix}_runs.csv and {prefix}_status.csv in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "production"))
    parser.add_argument("--grid", action="store_true", help="Restrict to M1, M3 and M5")
    parser.add_argument("--paper", action="store_true", help="Generate the manuscript tables and figures from complete production records")
    args = parser.parse_args()
    analyse(args.mode, grid=args.grid, paper=args.paper)
