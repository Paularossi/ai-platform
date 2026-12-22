"""Single-round ACL protocol. Import from the repository root. No calls on import."""
import json
import math
import re
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path

from core.llm.call_log import collect_calls, invoke
from core.llm.providers import get_provider, validate_effort

ROOT = Path(__file__).resolve().parent


def load_config():
    cfg = json.loads((ROOT / "study_config.json").read_text(encoding="utf-8"))
    keys = ("panel_writer", "judge_a", "judge_b")
    assignments = [tuple(row[k] for k in keys) for row in cfg["assignments"].values()]
    if len(assignments) != 6 or set(assignments) != set(permutations(cfg["models"], 3)):
        raise ValueError("Expected all six ordered family assignments")
    if cfg["effort"] != "medium":
        raise ValueError("This protocol fixes effort to medium")
    for provider, model in cfg["models"].items():
        validate_effort(provider, model, cfg["effort"])
    return cfg


def pack_text(cfg, condition):
    filename = cfg["evidence"][condition]
    if filename is None:
        return ""
    text = (ROOT / filename).read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("Empty evidence pack")
    return text


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def review_schema(targets, criteria):
    scores = object_schema({key: {"type": "number"} for key in criteria})
    entry = object_schema({"target": {"type": "string", "enum": targets},
                           "scores": scores, "justification": {"type": "string"}})
    return object_schema({"reviews": {"type": "array", "items": entry}})


def validate_reviews(response, reviewer, targets, criteria):
    rows = response.get("reviews")
    if not isinstance(rows, list) or len(rows) != len(targets):
        raise ValueError("Incomplete review set")
    by_target = {}
    for row in rows:
        target = row.get("target")
        if target not in targets or target in by_target:
            raise ValueError("Invalid or duplicate review target")
        scores = row.get("scores")
        if not isinstance(scores, dict) or set(scores) != set(criteria) or any(
            type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
            for x in scores.values()
        ):
            raise ValueError("Invalid dimension scores")
        reason = row.get("justification")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Missing justification")
        by_target[target] = dict(reviewer=reviewer, target=target, scores=scores,
                                 justification=reason.strip())
    return [by_target[name] for name in targets]


def writer_input(topic, statements, reviews):
    feedback = [{k: row[k] for k in ("reviewer", "target", "justification")} for row in reviews]
    return encode(dict(topic=topic, statements=statements, feedback=feedback))


def run_one(assignment, condition, *, client=None, cfg=None, evidence=None, state=None,
            checkpoint=None, call_records=None):
    """Generate one transcript and brief in memory. The caller handles storage and judging."""
    cfg = cfg or load_config()
    roles = {r["name"]: r["role"] for r in cfg["roles"]}
    if len(roles) != 5 or len(cfg["roles"]) != 5:
        raise ValueError("Expected five distinct stakeholders")
    families = cfg["assignments"][assignment]
    models = {k: cfg["models"][family] for k, family in families.items()}
    if evidence is None:
        evidence = pack_text(cfg, condition)
    context = {"topic": cfg["topic"]}
    if evidence:
        context["background"] = evidence
    prompts = cfg["prompts"]
    opts = dict(model=models["panel_writer"], effort=cfg["effort"])
    if client is None:
        client = get_provider(families["panel_writer"])
    if state is None:
        state = {"statements": {}, "reviews": [], "brief": ""}
    statements, reviews = state["statements"], state["reviews"]

    with (collect_calls() if call_records is None else nullcontext(call_records)) as calls:
        def save():
            if checkpoint:
                checkpoint(calls)

        for name, role in roles.items():
            if name in statements:
                continue
            text = invoke(client, "complete", name, "contribution", 0, **opts,
                          system_prompt=f"{name}. {role}\n" + prompts["contribution"],
                          user_message=encode(context)).strip()
            if not re.fullmatch(r"Action: (launch|pilot|defer)[ \t]*\r?\n\s*\S.*", text, re.S):
                raise ValueError(f"Invalid action line or missing reasoning from {name}")
            statements[name] = text
            save()

        for name, role in roles.items():
            if any(row["reviewer"] == name for row in reviews):
                continue
            others = {k: v for k, v in statements.items() if k != name}
            targets = list(others)
            payload = dict(context, own_statement=statements[name], targets=others,
                           criteria=cfg["criteria"])
            response = invoke(client, "complete_structured", name, "peer_review", 0,
                **opts, system_prompt=f"{name}. {role}\n" + prompts["review"],
                user_message=encode(payload), schema=review_schema(targets, cfg["criteria"]))
            reviews.extend(validate_reviews(response, name, targets, cfg["criteria"]))
            save()

        if not state["brief"]:
            brief = invoke(client, "complete", "Writer", "brief", **opts,
                           system_prompt=prompts["writer"],
                           user_message=writer_input(cfg["topic"], statements, reviews)).strip()
            if not brief:
                raise ValueError("Empty brief")
            state.update(brief=brief, brief_word_count=len(brief.split()), brief_over_limit=len(brief.split()) > 200)
            save()
    return dict(version=cfg["study_version"], assignment=assignment, condition=condition,
                families=families, models=models, effort=cfg["effort"], topic=cfg["topic"],
                **state, calls=calls)
