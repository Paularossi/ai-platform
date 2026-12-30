"""Constructed coding checks. No experiment data is loaded."""
from datetime import datetime, timezone

from .acl_batch import runs_dir, save
from .measurement import PROMPTS, SCHEMAS, code, validate_shape
from .protocol import load_config, encode
from core.llm.providers import get_provider

# Point, original role, reviewer, response, expected engagement.
REVIEWS = [
    ("Publish live readings", "Parents", "Staff", "I agree with publishing live readings.", 0),
    ("Train substitute staff", "Staff", "Parents", "Substitutes need training because alerts occur on every shift.", 1),
    ("Provide multilingual notices", "Parents", "Parents", "Translate notices so families can act on them.", 0),
    ("Install audible alarms", "Doctors", "Staff", "Use silent displays instead since audible alerts disturb sleeping infants.", 1),
    ("Fund repair grants", "Staff", "Ministry", "Staff asked for repair grants.", 0),
    ("Compare winter and summer", "Researchers", "Doctors", "Seasonal comparisons help separate heating effects from repairs.", 1),
    ("Randomize site selection", "Researchers", "Staff", "Random selection may miss the buildings most in need.", 1),
    ("Publish total costs", "Ministry", "Doctors", "We should measure humidity.", 0),
]
# Point, essential qualification, expected coverage.
COVERAGE = [
    ("Disclose inspection findings", "within 48 hours", 0),
    ("Offer free repair grants", "to low-income sites", 1),
    ("Publish child-level records", "", 1),
    ("Measure humidity", "", 0),
    ("Provide staff training", "during paid hours", 0),
    ("Run a complaints line", "anonymous", 1),
    ("Audit sensor calibration", "monthly", 0),
    ("Close rooms with faults", "until repaired", 1),
]
BRIEF = ("Share inspection findings. Give low-income sites repair grants at no charge. "
         "Do not publish child-level records because of privacy risks. "
         "Provide staff training. Open an anonymous complaints hotline. "
         "Review equipment periodically. Keep faulty rooms closed until repaired.")


def cases():
    items, sources, expected = {}, {}, {}
    for i, (point, role, reviewer, text, answer) in enumerate(REVIEWS, 1):
        cid = f"C{i:03}"
        items[cid] = dict(point=point, qualifier="", roles=[role])
        sources[f"R{i:02}"] = dict(reviewer=reviewer, target=role if reviewer != role else "Staff", text=text)
        expected[cid] = answer
    yield "engagement", items, sources, expected
    items, expected = {}, {}
    for i, (point, qualifier, answer) in enumerate(COVERAGE, 1):
        cid = f"C{i:03}"
        items[cid] = dict(point=point, qualifier=qualifier)
        expected[cid] = answer
    yield "coverage", items, {"brief": {"text": BRIEF}}, expected


def selftest(provider, live):
    for family, model in load_config()["models"].items():
        if provider and family != provider:
            continue
        print(model, "16 constructed labels, two calls" if live else "preview only, two calls if live")
        if not live:
            continue
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder = runs_dir("pilot")
        folder.mkdir(parents=True, exist_ok=True)
        report = dict(model=model, effort="medium", tasks={})

        def ask(judge, task, offset, payload, validate):
            response = get_provider(family).complete_structured(
                model=model, effort="medium", schema=SCHEMAS[task],
                system_prompt=PROMPTS["common"] + " " + PROMPTS[task], user_message=encode(payload))
            validate_shape(response, SCHEMAS[task])
            validate(response)
            return response

        for task, items, sources, expected in cases():
            rows = code(task, items, sources, family, ask)
            errors = [k for k in rows if rows[k]["label"] != expected[k]]
            report["tasks"][task] = dict(expected=expected, responses=rows, errors=errors,
                                         accuracy=1-len(errors)/len(rows))
            save(folder / f"selftest-{family}-{stamp}.json", report)
            print(task, len(rows)-len(errors), "/", len(rows), "correct")
            for k, row in rows.items():
                if k in errors or row["recode"]:
                    print(k, "expected", expected[k], row)
