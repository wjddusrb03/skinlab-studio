"""Paired 4.4 and 4.6 assessment with the six-feature test plus detection safeguards."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_holdout42 import family, metrics
from scripts.score_holdout43 import CUES, classify, decision, grade, totals

RANKS = tuple(range(25, 35))
VERSIONS = ("v44", "v46")


def _legacy(row):
    """Adapt both revisions to the immutable slots in the 4.3 evaluator."""
    return dict(
        row,
        v42=row.get("v44", {}),
        v43=row.get("v46", {}),
        votes={"v42": row["votes"]["v44"], "v43": row["votes"]["v46"]},
    )


def _names(node):
    if not isinstance(node, dict):
        return node
    return {key.replace("v43", "v46").replace("v42", "v44"): _names(v) for key, v in node.items()}


def _fixed(pairs, observations, grades):
    """Publish a separate strict check of family agreement for the outermost layer."""
    for key in ("top", "hair"):
        hits = {v: [] for v in VERSIONS}
        for row, g in zip(observations, grades, strict=True):
            acceptable = g["reference"][key]
            if not acceptable:
                continue
            for v in VERSIONS:
                hits[v].append(
                    (row["code"], bool(row.get(v)) and family(row[v][key]) in acceptable)
                )
        old, new = (dict(hits[v]) for v in VERSIONS)
        pairs["family_" + key] = {
            "v44": [sum(old.values()), len(old)],
            "v46": [sum(new.values()), len(new)],
            "gained": [k for k in old if new[k] and not old[k]],
            "lost": [k for k in old if old[k] and not new[k]],
        }


def extra_checks(report):
    # Only promote improved detection. A decline on wearers cannot be offset by
    # getting more negatives right elsewhere.
    pairs = report["paired"]
    rule = report["decision"]
    rule["previous_rule"] = rule["accept"]
    gains = {
        k: pairs[k]["v46_positive"][0] - pairs[k]["v44_positive"][0]
        for k in ("tie", "short", "skirt")
    }
    rule["wearers"] = gains
    rule["joint_gain"] = pairs["all"]["v46"][0] - pairs["all"]["v44"][0]
    rule["accept"] = (
        rule["previous_rule"]
        and min(gains.values()) >= 0
        and sum(gains.values()) > 0
        and rule["joint_gain"] > 0
    )


def _supplement(rows, main):
    """4.5 has exactly the same color chips as 4.4. Reuse only identical answers."""
    side = []
    for row in rows:
        a, b = row.get("v44", {}), row.get("v45", {})
        if any(a.get(k) != b.get(k) for k in ["hair", "top"]):
            raise ValueError("Unexpected 4.5 color change")
        refvotes = row["votes"]["v44"]
        row45 = dict(row, v46=b, votes=dict(v44=refvotes, v46=refvotes))
        side.append(grade(_legacy(row45)))
    result = {}
    for k in (*CUES, "both", "all"):
        scored = [
            (x["v43"][k], y["v43"][k])
            for x, y in zip(side, main, strict=True)
            if None not in (x["v42"][k], x["v43"][k], y["v43"][k])
        ]
        result[k] = dict(
            v45=[sum(a for a, _ in scored), len(scored)],
            v46=[sum(b for _, b in scored), len(scored)],
        )
    return result


def summarize(rows):
    if Counter(r["rank"] for r in rows) != Counter({r: 5 for r in RANKS}):
        raise ValueError("Expected 10 previously selected series with 5 characters each")
    for key in ("code", "sha256", "pixels"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("Repeated " + key)
    slots = [_legacy(row) for row in rows]
    grades = [grade(x) for x in slots]
    report = dict(
        caption=metrics([classify(x) for x in slots])["caption"],
        paired=totals(grades),
        titles={str(t): totals([g for g in grades if g["rank"] == t]) for t in RANKS},
        failed=[r["code"] for r in rows if not r.get("v44")],
        candidate_errors=[r["code"] for r in rows if r.get("v44") and not r.get("v46")],
    )
    report["decision"] = decision(report)
    report = _names(report)
    extra_checks(report)
    _fixed(report["paired"], rows, grades)
    # Count per-person changes separately from pooled attributes.
    report["people"] = {
        direction: sorted(set().union(*(report["paired"][k][direction] for k in CUES)))
        for direction in ("gained", "lost")
    }
    report["supplementary"] = _supplement(rows, grades)
    return report, [_names(g) for g in grades]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    root = p.parse_args().directory
    report, grades = summarize(json.loads((root / "observations.json").read_bytes()))
    for name, value in [("summary", report), ("grades", grades)]:
        if json.loads((root / (name + ".json")).read_bytes()) != value:
            raise ValueError("Mismatch: " + name)
    print(report["decision"])


if __name__ == "__main__":
    main()
