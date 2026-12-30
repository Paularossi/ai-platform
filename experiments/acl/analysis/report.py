"""Tables for the ACL manuscript. Each deliberation has equal weight within its group."""
from collections import Counter, defaultdict
import json
from statistics import fmean

import numpy as np

from ..runner.measurement import require

PRIMARY = "r1_reviews"
COMBINED = "r2_combined"
ORDERS = ("original", "reversed")
EVIDENCE = ("E0", "E1", "E2")
PANELS = {"OpenAI": "GPT", "Anthropic": "Claude", "Google": "Gemini"}


def check_design(rows, repetitions):
    blocks = [f"B{i:02}" for i in range(1, repetitions + 1)]
    require(len(rows) == 18 * repetitions, "Incomplete production design")
    for block in blocks:
        group = [r for r in rows if r["block"] == block]
        require(len({r["deliberation"] for r in group}) == 9, f"{block}: expected nine deliberations")
        for panel in PANELS:
            for condition in EVIDENCE:
                pair = [r for r in group if r["panel"] == panel and r["condition"] == condition]
                require(len(pair) == 2 and {r["ordering"] for r in pair} == set(ORDERS),
                        f"{block}: missing or duplicate judge order")
                a, b = pair
                require(a["deliberation"] == b["deliberation"] and
                        (a["model_a"], a["model_b"]) == (b["model_b"], b["model_a"]),
                        f"{block}: incorrect judge pairing")
    return blocks


def mean(rows, field):
    return fmean(r[field] for r in rows)


def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def estimates(tables, blocks):
    # Every contrast uses the same draws, with all nine deliberations kept together.
    n = len(blocks)
    draws = np.random.default_rng(2027).integers(0, n, (10_000, n))
    results = {}

    def block_rates(rows, field):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["block"]].append(row[field])
        require(all(grouped[b] for b in blocks), f"Missing block for {field}")
        return np.array([fmean(grouped[b]) for b in blocks])

    def add(group, metric, values, unit="percent"):
        key = (group, metric)
        row = results.setdefault(key, dict(group=group, metric=metric, unit=unit))
        lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
        for name, value in (("mean", fmean(values)), ("low95", lo), ("high95", hi)):
            row[f"{order}_{name}"] = round(100 * value, 6)

    for order in ORDERS:
        runs = select(tables["runs"], ordering=order, judge="judge_a")
        branches = {name: block_rates(select(runs, analysis=name), "loss")
                    for name in (PRIMARY, COMBINED, "r2_reviews", "r2_revisions")}
        main = select(runs, analysis=PRIMARY)
        for group in ("overall", *EVIDENCE):
            rows = main if group == "overall" else select(main, condition=group)
            for metric in ("attrition", "engaged_omission", "loss", "rho"):
                add(group, metric, block_rates(rows, metric))
        for panel in (None, *PANELS):
            rows = main if panel is None else select(main, panel=panel)
            label = PANELS.get(panel, "overall")
            losses = {e: block_rates(select(rows, condition=e), "loss") for e in EVIDENCE}
            if panel:
                add(label, "coverage", block_rates(rows, "coverage"))
                for e in EVIDENCE:
                    add(label + "/" + e, "loss", losses[e])
            add(label, "E2_minus_E0", losses["E2"] - losses["E0"], "pp")
        for name, values in branches.items():
            if name != PRIMARY:
                add(name, "loss", values)
        for left, right in ((COMBINED, PRIMARY), ("r2_reviews", PRIMARY), (COMBINED, "r2_reviews")):
            add(left + "_minus_" + right, "loss", branches[left] - branches[right], "pp")
        roles = select(tables["stakeholders"], ordering=order)
        for role in sorted({r["role"] for r in roles}):
            add(role, "coverage", block_rates(select(roles, role=role), "coverage"))
    return list(results.values())


def opening_groups(main):
    """These are two partitions of the same sample, not five independent conditions."""
    for order in ORDERS:
        rows = select(main, ordering=order, judge="judge_a")
        for group in ("unanimous", "non-unanimous", *EVIDENCE):
            if group in EVIDENCE:
                sample = select(rows, condition=group)
            else:
                sample = [r for r in rows if (r["opening_action_agreement"] == 1) == (group == "unanimous")]
            if not sample:
                continue
            counts = Counter(r["panel"] for r in sample)
            yield dict(order=order, group=group, deliberations=len(sample),
                       **{label: counts[p] for p, label in PANELS.items()},
                       opening_contributions=sum(r["openings"] for r in sample),
                       words_per_opening=round(mean(sample, "r1_words_mean"), 3),
                       **{k: round(mean(sample, k), 3) for k in ("inventory", "eligible")},
                       **{k + "_pct": round(100 * mean(sample, k), 6)
                          for k in ("engagement", "coverage", "loss", "rho")})


def judge_comparisons(main, agreement):
    """A model that is Judge A originally becomes Judge B under reversal."""
    rates = {}
    for order in ORDERS:
        for judge in ("judge_a", "judge_b", "agreed"):
            rows = select(main, ordering=order, judge=judge)
            rates[order, judge] = mean(rows, "loss") * 100
            for field in ("loss", "rho"):
                yield (PRIMARY, judge, field, order, "percent", mean(rows, field) * 100)
        gap = abs(rates[order, "judge_a"] - rates[order, "judge_b"])
        yield (PRIMARY, "both", "absolute_classifier_gap", order, "pp", gap)
        for analysis in (PRIMARY, COMBINED):
            for task in ("engagement", "coverage", "mandate"):
                rows = select(agreement, ordering=order, analysis=analysis, task=task)
                if not rows:
                    continue
                yield (analysis, "both", task + "_agreement", order, "percent", 100 * mean(rows, "agreement"))
                defined = [r for r in rows if r["kappa"] is not None]
                if task == "mandate":
                    yield (analysis, "both", "undefined_mandate_kappa", order, "count", len(rows) - len(defined))
                elif defined:
                    yield (analysis, "both", task + "_kappa", order, "kappa", mean(defined, "kappa"))
    for old, new in (("judge_a", "judge_b"), ("judge_b", "judge_a")):
        delta = rates["reversed", new] - rates["original", old]
        yield (PRIMARY, "original_" + old, "inventory_change", "reversed_minus_original", "pp", delta)


def collect_checks(records, counts):
    first, second, a, b = records
    for record in records:
        counts.update("calls_" + c["status"] for c in record["calls"])
    if not first.get("reused_from"):
        for role, opening in first["transcript"]["statements"].items():
            before = opening.strip().splitlines()[0].strip()
            after = second["transcript"]["revisions"][role].strip().splitlines()[0].strip()
            if before != after:
                counts["launch_to_pilot"] += int((before, after) == ("Action: launch", "Action: pilot"))
    eligible = {k for k, item in a["inventory"].items() if item["eligible"]}
    roles = set(first["transcript"]["statements"])
    # Reviews are shared by the two briefs. Count them only once.
    for record, task, expected in (
        (a, "engagement", eligible), (b, "revision_engagement", eligible),
        (a, "coverage", set(a["inventory"])), (b, "coverage", set(a["inventory"])),
        (a, "mandate", roles), (b, "revision_mandate", roles),
    ):
        for judge in ("judge_a", "judge_b"):
            labels = record["labels"][judge][task]
            require(set(labels) == expected, f"Incomplete {judge} {task} labels")
            counts["positive_labels"] += sum(x["value"] for x in labels.values())
            counts["recoded"] += sum(bool(x["recode"]) for x in labels.values())


def checks(tables, main, selftests):
    counts = tables["counts"]
    for metric, value in sorted(counts.items()):
        yield ("production", metric, value)
    rows = select(main, ordering="original", judge="judge_a")
    yield ("production", "deliberations", len(rows))
    for stage in ("opening", "revised"):
        key = stage + "_action_agreement"
        yield (stage, "unanimous", sum(r[key] == 1 for r in rows))
        yield (stage, "mean_modal_support_pct", round(mean(rows, key) * 100, 6))
    for field in ("action_changes", "r1_over_limit", "review_over_limit", "r2_over_limit",
                  "brief1_over_limit", "brief2_over_limit"):
        yield ("production", field, sum(r[field] for r in rows))
    for order in ORDERS:
        rows = select(main, ordering=order, judge="judge_a")
        yield (order, "both_omission_types", sum(r["loss"] > 0 and r["engaged_omission"] > 0 for r in rows))
        yield (order, "unanimous_with_loss", sum(r["loss"] > 0 and r["opening_action_agreement"] == 1 for r in rows))
        for field in ("inventory", "universal", "disputed", "missing"):
            yield (order, field, sum(r[field] for r in rows))
        for assignment in sorted({r["assignment"] for r in rows}):
            group = select(rows, assignment=assignment)
            for field in ("inventory", "disputed", "missing"):
                yield (assignment, field, sum(r[field] for r in group))
    for path in sorted(selftests.glob("selftest-*.json")):
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        for task, check in report["tasks"].items():
            total = len(check["expected"])
            yield (report["model"], task + "_correct", total - len(check["errors"]))
            yield (report["model"], task + "_total", total)


def paper_tables(tables, repetitions, selftests):
    blocks = check_design(tables["diagnostics"], repetitions)
    diag = {r["pair"]: r for r in tables["diagnostics"]}
    main = [{**diag[r["pair"]], **r} for r in select(tables["runs"], analysis=PRIMARY)]
    judges = judge_comparisons(main, tables["agreement"])
    return {
        "results": estimates(tables, blocks),
        "groups": list(opening_groups(main)),
        "judges": [dict(analysis=a, classifier=c, metric=m, ordering=o, unit=u, value=round(v, 6))
                   for a, c, m, o, u, v in judges],
        "checks": [dict(group=g, metric=m, value=v) for g, m, v in checks(tables, main, selftests)],
    }
