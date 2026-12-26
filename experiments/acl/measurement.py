"""Section 4 coding tasks and deterministic metrics for one- or two-round ACL runs."""
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

from markdown_it import MarkdownIt

from .protocol import object_schema

PROMPTS = json.loads(Path(__file__).with_name("measurement_prompts.json").read_text(encoding="utf-8"))
VERSION = "round-aware-1"
CHUNK = 20
TEXT = {"type": "string"}
BOOL = {"type": "boolean"}


def array(item):
    return {"type": "array", "items": item}


ITEM = object_schema(dict(point=TEXT, qualifier=TEXT,
                          origins=array(object_schema(dict(role=TEXT, quote=TEXT)))))
CHECK = object_schema(dict(id=TEXT, valid=BOOL, reason=TEXT))
LABEL = object_schema(dict(id=TEXT, value=BOOL, source=TEXT, quote=TEXT, reason=TEXT))
SCHEMAS = {
    "inventory": object_schema(dict(items=array(ITEM))),
    "verify": object_schema(dict(checks=array(CHECK), missing=array(ITEM))),
    **{name: object_schema(dict(labels=array(LABEL))) for name in ("engagement", "coverage", "mandate",
                                                                                "revision_engagement", "revision_mandate")}
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(s):
    return " ".join(s.split())


# Ignore only paired emphasis and inline code delimiters. Do not erase literal
# operators, identifiers, strikethroughs, punctuation or words from the source.
_INLINE = MarkdownIt("zero").enable(["emphasis", "backticks"])


def unstyled(text):
    tokens = _INLINE.parseInline(text)[0].children
    return norm("".join(token.content for token in tokens))


def quoted(span, text):
    span, text = norm(span), norm(text)
    if not span or span in text:
        return bool(span)
    if not any(marker in span or marker in text for marker in ("*", "_", "`")):
        return False
    plain = unstyled(span)
    return bool(plain) and plain in unstyled(text)


_TYPOGRAPHY = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'",
                             "‐": "-", "‑": "-", "–": "-", "—": "-",
                             "…": "...", "\u00ad": None, "\u200b": None})


def _origin_text(value):
    value = unicodedata.normalize("NFC", value).translate(_TYPOGRAPHY)
    value = re.sub(r"(?m)^[ \t]*(?:#{1,6}|[-*+•])[ \t]+", "", value)
    value = unstyled(norm(value))
    # Fold prose, keeping symbols, mixed-case identifiers and short units intact.
    def fold(match):
        word = match.group()
        if word.istitle() or (len(word) >= 3 and word.isupper()):
            return word.lower()
        return word
    value = re.sub(r"\b[^\W\d_]{2,}\b", fold, value)
    value = re.sub(r"(?<=[a-z]) *- *(?=[a-z])", " ", value)
    return re.sub(r"\s+([,.:;!?])", r"\1", value)


def origin_quoted(span, text):
    """Ignore presentation differences only in citations of opening statements."""
    if quoted(span, text):
        return True
    excerpt = _origin_text(span)
    if len(excerpt) >= 2 and excerpt[0] == excerpt[-1] and excerpt[0] in ('"', "'"):
        excerpt = excerpt[1:-1].strip()
    excerpt = excerpt.removesuffix(".").strip()
    if not re.search(r"\w", excerpt):
        return False
    return re.search(r"(?<!\w)" + re.escape(excerpt) + r"(?!\w)", _origin_text(text)) is not None


def validate_shape(value, schema):
    kind = schema["type"]
    require(type(value) is {"array": list, "object": dict, "string": str, "boolean": bool}[kind],
            f"Expected {kind}")
    if kind == "object":
        require(value.keys() == schema["properties"].keys(), "Missing or unexpected fields")
        for key, sub in schema["properties"].items():
            validate_shape(value[key], sub)
    elif kind == "array":
        for row in value:
            validate_shape(row, schema["items"])


class RetryableResponseError(ValueError):
    """A judge response that can be requested again with the same inputs."""


class ResponseIDError(RetryableResponseError):
    """The judge did not return exactly one row per requested ID."""


class OriginQuoteError(RetryableResponseError):
    """An inventory citation could not be verified against its speaker."""


def index(rows, ids):
    mapped = {r["id"]: r for r in rows}
    if len(mapped) != len(rows) or set(mapped) != set(ids):
        counts = Counter(r["id"] for r in rows)
        duplicates = sorted(k for k, n in counts.items() if n > 1)
        raise ResponseIDError(f"Duplicate, missing or unknown IDs: missing={sorted(set(ids)-set(mapped))}, "
                              f"duplicate={duplicates}, unknown={sorted(set(mapped)-set(ids))}")
    return mapped


def _restore_check_quote(span, text):
    """Recover an indirect question only after 'check' with a unique verbatim tail."""
    head, _, tail = span.partition(" ")
    if head.lower() not in ("whether", "if") or len(tail.split()) < 8 or text.count(tail) != 1:
        return None
    other = "if" if head.lower() == "whether" else "whether"
    match = re.search(r"\bcheck (" + other + " " + re.escape(tail) + r")(?!\w)", text)
    return match.group(1) if match else None


def inventory(rows, statements):
    result = {}
    seen = set()
    for number, row in enumerate(rows, 1):
        key = (norm(row["point"]).casefold(), norm(row["qualifier"]).casefold())
        require(key[0] and key not in seen, "Empty or duplicate consideration")
        seen.add(key)
        # Preserve every citation, but each stakeholder counts only once.
        roles = list(dict.fromkeys(src["role"] for src in row["origins"]))
        require(roles, "Missing origins")
        citations = []
        for src in row["origins"]:
            role = src["role"]
            if role not in statements:
                raise OriginQuoteError(f"Unverified origin quote for item {number} ({role})")
            if not origin_quoted(src["quote"], statements[role]):
                restored = _restore_check_quote(src["quote"], statements[role])
                if not restored:
                    raise OriginQuoteError(f"Unverified origin quote for item {number} ({role})")
                src = {**src, "quote": restored}
            citations.append(src)
        result[f"C{number:03}"] = {**row, "origins": citations, "roles": roles, "eligible": len(roles) < len(statements)}
    return result


def validate_labels(rows, items, sources, task):
    result = {}
    for cid, row in index(rows, items).items():
        if not norm(row["reason"]):
            raise RetryableResponseError(f"Missing label rationale for {cid}")
        source = row["source"]
        text = sources.get(source, {})
        problem = None
        if row["value"]:
            if task == "engagement" and text.get("reviewer") in items[cid]["roles"]:
                problem = "originator"
            elif task == "revision_engagement" and source in items[cid]["roles"]:
                problem = "originator"
            elif task in ("mandate", "revision_mandate") and source != cid:
                problem = "wrong stakeholder"
            elif not quoted(row["quote"], text.get("text", "")):
                problem = "unsupported quote"
        result[cid] = {**row, "label": int(row["value"] and not problem), "recode": problem}
    return result


def chunks(task, items, sources, judge, ask):
    def run_chunk(start, group):
        def check(response):
            validate_labels(response["labels"], group, sources, task)
        response = ask(judge, task, start, dict(items=group, sources=sources), check)
        return validate_labels(response["labels"], group, sources, task)

    entries = list(items.items())
    for start in range(0, len(entries), CHUNK):
        yield run_chunk, start, dict(entries[start:start + CHUNK])


def code(task, items, sources, judge, ask):
    labels = {}
    for fn, start, group in chunks(task, items, sources, judge, ask):
        labels.update(fn(start, group))
    return labels


def measure(record, ask, baseline=None, workers=1):
    data = record["transcript"]
    statements = data["statements"]
    opening = {"statements": statements}

    def check_inventory(response):
        if not response["items"]:
            raise RetryableResponseError("Empty opening inventory")
        inventory(response["items"], statements)

    if baseline:
        items = baseline["inventory"]
    else:
        raw = ask("judge_a", "inventory", 0, opening, check_inventory)
        items = inventory(raw["items"], statements)

    def check_verification(response):
        index(response["checks"], items)
        inventory(response["missing"], statements)
        require(all(r["valid"] or norm(r["reason"]) for r in response["checks"]), "Unexplained objection")

    verification = (baseline["verification"] if baseline else
                    ask("judge_b", "verify", 0, dict(opening, items=items), check_verification))
    reviews = {f"R{i:02}": dict(reviewer=r["reviewer"], target=r["target"], text=r["justification"])
               for i, r in enumerate(data["reviews"], 1)}
    points = {k: dict(point=v["point"], qualifier=v["qualifier"]) for k, v in items.items()}
    eligible = {k: dict(points[k], roles=v["roles"]) for k, v in items.items() if v["eligible"]}
    mandates = {r["name"]: r["role"] for r in record["setup"]["roles"]}
    jobs = []
    judges = ("judge_a", "judge_b")
    labels = {j: dict(baseline["labels"][j]) if baseline else {} for j in judges}
    revisions = {}
    def enqueue(task, subset, sources, destination):
        for judge in judges:
            destination.setdefault(judge, {})[task] = {}
        # Alternate providers within each chunk. Each job sees only its own sources.
        streams = [chunks(task, subset, sources, j, ask) for j in judges]
        for pair in zip(*streams, strict=True):
            for j, args in zip(judges, pair):
                jobs.append((destination[j][task], args, j))

    if not baseline:
        enqueue("engagement", eligible, reviews, labels)
    enqueue("coverage", points, {"brief": {"text": data["brief"]}}, labels)
    if not baseline:
        enqueue("mandate", mandates, {k: {"text": v} for k, v in statements.items()}, labels)
    if "revisions" in data:
        sources = {role: {"text": text} for role, text in data["revisions"].items()}
        enqueue("revision_engagement", eligible, sources, revisions)
        enqueue("revision_mandate", mandates, sources, revisions)

    def execute(job):
        fn, start, group = job[1]
        return fn(start, group)

    if workers == 1:
        for job in sorted(jobs, key=lambda job: job[2]):
            job[0].update(execute(job))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for (dest, _, _), result in zip(jobs, pool.map(execute, jobs)):
                    dest.update(result)
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
    actions = Counter(v.splitlines()[0].split(":")[1].strip() for v in statements.values())
    result = dict(inventory=items, verification=verification, labels=labels,
                action_counts=dict(actions), action_agreement=max(actions.values()) / len(statements),
                metrics=metrics(items, labels, list(statements)))
    if "revisions" in data:
        for judge in judges:
            labels[judge].update(revisions[judge])
        revision_metrics(result)
    return result


def refresh_quotes(result, transcript):
    """Apply current matching to old unsupported labels in memory, after hash checks."""
    changed = 0
    for tasks in result["labels"].values():
        for task, rows in tasks.items():
            for row in rows.values():
                if row.get("recode") != "unsupported quote" or not row["value"]:
                    continue
                source = row["source"]
                if task == "engagement":
                    texts = {f"R{i:02}": r["justification"] for i, r in enumerate(transcript["reviews"], 1)}
                elif task == "coverage":
                    texts = {"brief": transcript["brief"]}
                elif task == "mandate":
                    texts = transcript["statements"]
                else:
                    texts = transcript.get("revisions", {})
                if quoted(row["quote"], texts.get(source, "")):
                    row.update(label=1, recode=None, formatting_recovered=True)
                    changed += 1
    if changed:
        if "revisions" in transcript:
            revision_metrics(result)
        else:
            result["metrics"] = metrics(result["inventory"], result["labels"], list(transcript["statements"]))
    return changed


def revision_metrics(result):
    """Recompute all R2 analyses from the same item labels and Brief 2."""
    labels = result["labels"]
    roles = list(labels["judge_a"]["mandate"])
    for source, key in (("revision", "revision_only_metrics"), ("combined", "metrics"),
                        ("review", "review_only_metrics")):
        selected = {}
        for judge, rows in labels.items():
            review, revision = rows["engagement"], rows["revision_engagement"]
            require(review.keys() == revision.keys(), "Mismatched engagement IDs")
            engagement = revision if source == "revision" else review
            if source == "combined":
                engagement = {k: {"label": max(review[k]["label"], revision[k]["label"])}
                              for k in review}
            selected[judge] = dict(engagement=engagement, coverage=rows["coverage"],
                                   mandate=rows["revision_mandate"])
        result[key] = metrics(result["inventory"], selected, roles)
    result.pop("combined_metrics", None)  # Older snapshots used this key for the sensitivity result.
    result["primary_engagement"] = "combined"


def ratio(x, n):
    return x / n if n else None


def agreement(pairs):
    n = len(pairs)
    same = sum(a == b for a, b in pairs)
    a1 = sum(a for a, b in pairs)
    b1 = sum(b for a, b in pairs)
    expected = a1*b1 + (n-a1)*(n-b1)
    return dict(n=n, disagreements=n-same, agreement=ratio(same, n),
                kappa=ratio(n*same-expected, n*n-expected))


OUTCOMES = {(0, 0): "unaddressed_loss", (0, 1): "covered_without_engagement",
            (1, 0): "engaged_omission", (1, 1): "engaged_and_covered"}


def rates(outcomes):
    n = len(outcomes)
    counts = Counter(outcomes.values())
    loss = counts["unaddressed_loss"]
    engaged = counts["engaged_omission"]
    omitted = loss + engaged
    return dict(eligible=n, outcomes=outcomes, counts={v: counts[v] for v in OUTCOMES.values()},
                loss=ratio(loss, n), attrition=ratio(omitted, n), rho=ratio(loss, omitted),
                engaged_omission=ratio(engaged, n), coverage=ratio(n-omitted, n),
                engagement=ratio(engaged+counts["engaged_and_covered"], n))


def metrics(items, labels, roles):
    a, b = labels["judge_a"], labels["judge_b"]
    result = {"universal": [k for k, v in items.items() if not v["eligible"]],
              "agreement": {task: agreement([(row["label"], b[task][k]["label"])
                                              for k, row in rows.items()]) for task, rows in a.items()}}
    for name, values in {**labels, "agreed": a}.items():
        def keep(task, k):
            return name != "agreed" or a[task][k]["label"] == b[task][k]["label"]
        outcomes = {k: OUTCOMES[e["label"], values["coverage"][k]["label"]]
                    for k, e in values["engagement"].items() if keep("engagement", k) and keep("coverage", k)}
        group = rates(outcomes)
        group["stakeholders"] = {}
        for role in roles:
            ids = [k for k, v in items.items() if role in v["roles"]]
            covered = [values["coverage"][k]["label"] for k in ids if keep("coverage", k)]
            eligible = [k for k in ids if k in outcomes]
            group["stakeholders"][role] = dict(
                n=len(covered), covered=sum(covered), coverage=ratio(sum(covered), len(covered)),
                eligible=len(eligible), loss=ratio(sum(outcomes[k] == "unaddressed_loss" for k in eligible), len(eligible)))
        mandates = [r["label"] for k, r in values["mandate"].items() if keep("mandate", k)]
        group["mandate_retention"] = ratio(sum(mandates), len(mandates))
        result[name] = group
    return result
