"""Offline paired ACL analysis. Reads JSON snapshots, writes only mode-specific CSVs."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean, stdev

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.acl.acl_batch import analysis_dir, run_dir, runs_dir, replace_output, digest, schedule
from experiments.acl.measure_batch import check_run, protocol_hash, read
from experiments.acl.measurement import metrics, require, revision_metrics, refresh_quotes
from experiments.acl.protocol import load_config, pack_text
from experiments.acl.reverse_judges import validate_reuse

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


def read_prices(path):
    """Optional effective USD prices per million tokens, supplied by the researcher."""
    prices = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            model = row["model"]
            rates = tuple(float(row[k]) for k in ("input_usd_per_million", "output_usd_per_million"))
            require(model and model not in prices and all(math.isfinite(r) and r >= 0 for r in rates),
                    f"Invalid or duplicate prices for {model}")
            prices[model] = rates
    return prices


def usage_rows(records, prices):
    groups = defaultdict(list)
    for record in records:
        for call in record["calls"]:
            model = call.get("model") or record["setup"]["models"]["panel_writer"]
            groups[model].append(call["usage"])
    for model, usage in groups.items():
        row = dict(model=model, calls=len(usage), estimated_usd=None)
        for field in ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
                      "cache_creation_input_tokens"):
            values = [u.get(field) for u in usage]
            row[field] = sum(values) if None not in values else None
        if model in prices and None not in (row["input_tokens"], row["output_tokens"]):
            inp, out = prices[model]
            row["estimated_usd"] = (row["input_tokens"] * inp + row["output_tokens"] * out) / 1e6
        yield row


def diagnostics(records):
    first, second, a, b = records
    t = second["transcript"]
    limits = second["setup"]["word_limits"]
    calls = [call for r in records for call in r["calls"]]
    spans = sorted((datetime.fromisoformat(c["created_at"]), timedelta(milliseconds=c["duration_ms"]))
                   for c in calls)
    # Union of call intervals excludes retry gaps and avoids counting parallel time twice.
    active = timedelta()
    end = None
    for start, duration in spans:
        finish = start + duration
        active += max(timedelta(), finish - max(start, end or start))
        end = max(finish, end or finish)
    row = dict(inventory=len(a["inventory"]), universal=sum(not v["eligible"] for v in a["inventory"].values()),
               disputed=sum(not x["valid"] for x in a["verification"]["checks"]),
               missing=len(a["verification"]["missing"]), calls=len(calls),
               failures=sum(len(r["failures"]) for r in records), active_seconds=active.total_seconds(),
               opening_action_agreement=a["action_agreement"], revised_action_agreement=b["revised_action_agreement"],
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
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        values = [c["usage"].get(field) for c in calls]
        row[field] = sum(values) if values and None not in values else None
    return row


def analyse_pair(records, base, tables):
    first, second, a, b = records
    roles = list(first["transcript"]["statements"])
    # Rebuild from saved labels in memory, including pilots scored before the definition changed.
    refresh_quotes(a, first["transcript"])
    refresh_quotes(b, second["transcript"])
    revision_metrics(b)
    variants = {
        "r1_reviews": metrics(a["inventory"], a["labels"], roles),
        "r2_combined": b["metrics"],
    }
    # Keep exploratory definitions out of the selected contrast and its averages.
    for name, stats in (("r2_revisions", b["revision_only_metrics"]), ("r2_reviews", b["review_only_metrics"])):
        for judge in (*JUDGES, "agreed"):
            data = stats[judge]
            row = dict(base, analysis=name, judge=judge, eligible=data["eligible"], **data["counts"])
            row.update({k: data[k] for k in RATES})
            row.update({"engagement_" + k: v for k, v in stats["agreement"]["engagement"].items()})
            tables["supplementary"].append(row)
    tables["diagnostics"].append({**base, **diagnostics(records)})
    for analysis, stats in variants.items():
        meta = dict(base, analysis=analysis)
        for task, scores in stats["agreement"].items():
            tables["agreement"].append(dict(meta, task=task, **scores))
        for judge in (*JUDGES, "agreed"):
            data = stats[judge]
            row = dict(meta, judge=judge, eligible=data["eligible"], **data["counts"])
            for rate in RATES:
                row[rate] = data[rate]
            tables["runs"].append(row)
            for role, scores in data["stakeholders"].items():
                tables["stakeholders"].append(dict(meta, judge=judge, role=role, **scores))

    for judge in JUDGES:
        left, right = "r1_reviews", "r2_combined"
        before, after = variants[left][judge], variants[right][judge]
        row = dict(base, judge=judge, comparison=right + "_minus_" + left)
        for rate in RATES:
            x, y = before[rate], after[rate]
            row[rate + "_delta_pp"] = None if x is None or y is None else 100 * (y - x)
        lost = [{k for k, v in group["outcomes"].items() if v == "unaddressed_loss"}
                for group in (before, after)]
        row.update(newly_lost=len(lost[1] - lost[0]), no_longer_lost=len(lost[0] - lost[1]),
                   lost_in_both=len(lost[0] & lost[1]))
        tables["paired"].append(row)

    checks = {c["id"]: c for c in a["verification"]["checks"]}
    for cid, point in a["inventory"].items():
        row = dict(base, item=cid, point=point["point"], qualifier=point["qualifier"],
                   roles=" | ".join(point["roles"]), eligible=point["eligible"],
                   disputed=not checks[cid]["valid"], objection=checks[cid]["reason"],
                   quotes=" | ".join(x["role"] + ": " + x["quote"] for x in point["origins"]))
        for judge in JUDGES:
            for analysis, stats in variants.items():
                row[judge + "_" + analysis] = stats[judge]["outcomes"].get(cid, "universal")
            for name, result, task in (("review", a, "engagement"), ("revision", b, "revision_engagement"),
                                       ("brief1", a, "coverage"), ("brief2", b, "coverage")):
                label = result["labels"][judge][task].get(cid, {})
                row[judge + "_" + name] = label.get("label")
                row[judge + "_" + name + "_recode"] = label.get("recode")
                row[judge + "_" + name + "_formatting_recovered"] = label.get("formatting_recovered", False)
        tables["items"].append(row)


def judge_order_rows(tables):
    """Contrast the same assessor on identical text under two independently extracted inventories."""
    counts = {r["pair"]: r["inventory"] for r in tables["diagnostics"]}
    lookup = {(r["pair"], r["analysis"], r["judge"]): r for r in tables["runs"]}
    for new in tables["runs"]:
        if new["ordering"] != "reversed" or new["judge"] not in JUDGES:
            continue
        parent = new["deliberation"]
        old_role = "judge_b" if new["judge"] == "judge_a" else "judge_a"
        old = lookup.get((parent, new["analysis"], old_role))
        if not old:
            continue
        row = dict(deliberation=parent, reversed_pair=new["pair"], panel=new["panel"],
                   condition=new["condition"], analysis=new["analysis"],
                   assessor=new["model_a" if new["judge"] == "judge_a" else "model_b"],
                   original_role=old_role, reversed_role=new["judge"],
                   original_inventory=counts[parent], reversed_inventory=counts[new["pair"]],
                   original_eligible=old["eligible"], reversed_eligible=new["eligible"])
        for rate in RATES:
            x, y = old[rate], new[rate]
            row["original_" + rate] = x
            row["reversed_" + rate] = y
            row[rate + "_delta_pp"] = None if x is None or y is None else 100 * (y - x)
        yield row


def overview(tables):
    for source, keys, fields in (
            ("runs", ("analysis", "judge"), RATES),
            ("paired", ("comparison", "judge"), tuple(k + "_delta_pp" for k in RATES)),
            ("agreement", ("analysis", "task"), ("agreement", "kappa")),
            ("stakeholders", ("analysis", "judge", "role"), ("loss", "coverage"))):
        for dims in ((), ("panel",), ("condition",), ("assignment",), ("assignment", "condition")):
            groups = defaultdict(list)
            for row in tables[source]:
                groups[(row.get("ordering", "original"),) + tuple(row[k] for k in dims + keys)].append(row)
            for values, group in sorted(groups.items()):
                meta = dict(zip(("ordering",) + dims + keys, values))
                for field in fields:
                    numbers = [r[field] for r in group if r[field] is not None]
                    yield dict(source=source, grouping="+".join(dims) or "overall", **meta,
                               metric=field, pairs=len(group), defined=len(numbers),
                               mean=fmean(numbers) if numbers else None,
                               sd=stdev(numbers) if len(numbers) > 1 else None)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        columns = ["deliberation", "reversed_pair", "analysis", "assessor"]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            # Prevent quoted model text from becoming a spreadsheet formula.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
    replace_output(tmp, path)


def analyse(mode, folder=None, grid=False, prices=None):
    folder = folder or runs_dir(mode)
    cfg = load_config()
    fingerprint = digest([cfg, {key: pack_text(cfg, key) for key in cfg["evidence"]}])
    tables = defaultdict(list)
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
                tables["usage"].extend(dict(base, **r) for r in usage_rows(records, prices or {}))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{rid}: {exc}") from exc
        tables["status"].append(dict(base, status=status))
    count = len(tables["diagnostics"])
    print(f"{count}/{len(cells)} complete pairs. Only complete pairs enter the analysis.")
    if not count:
        raise ValueError("No complete pairs. No exports updated.")
    tables["overview"] = list(overview(tables))
    prefix = mode + "_grid" if grid else mode
    if not grid:
        tables["judge_order"] = list(judge_order_rows(tables))
        print(len({r["deliberation"] for r in tables["runs"]}), "distinct deliberations")
    dest = analysis_dir(folder)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(dest / f"{prefix}_{name}.csv", rows)
    for r in tables["overview"]:
        if r["grouping"] == "overall" and r["source"] == "runs" and r["metric"] == "loss":
            value = "undefined" if r["mean"] is None else f'{r["mean"]:.1%}'
            print(r["ordering"], r["analysis"], r["judge"], value)
    print(f"Saved {prefix}_*.csv in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "production"))
    parser.add_argument("--grid", action="store_true", help="Restrict to M1, M3 and M5")
    parser.add_argument("--prices", type=Path, help="Optional CSV of effective USD prices per million tokens")
    args = parser.parse_args()
    analyse(args.mode, grid=args.grid, prices=read_prices(args.prices) if args.prices else None)
