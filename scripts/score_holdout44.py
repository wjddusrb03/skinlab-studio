"""Paired 4.3 and 4.4 assessment with the previous six-feature acceptance test."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_holdout42 import family, metrics
from scripts.score_holdout43 import CUES, classify, decision, grade, totals

RANKS = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11)
VERSIONS = ("v43", "v44")


def _legacy(row):
    """Adapt both revisions to the immutable slots in the 4.3 evaluator."""
    return dict(
        row,
        v42=row.get("v43", {}),
        v43=row.get("v44", {}),
        votes={"v42": row["votes"]["v43"], "v43": row["votes"]["v44"]},
    )


def _names(node):
    if not isinstance(node, dict):
        return node
    return {key.replace("v43", "v44").replace("v42", "v43"): _names(v) for key, v in node.items()}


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
            "v43": [sum(old.values()), len(old)],
            "v44": [sum(new.values()), len(new)],
            "gained": [k for k in old if new[k] and not old[k]],
            "lost": [k for k in old if old[k] and not new[k]],
        }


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
        failed=[r["code"] for r in rows if not r.get("v43")],
        candidate_errors=[r["code"] for r in rows if r.get("v43") and not r.get("v44")],
    )
    report["decision"] = decision(report)
    report = _names(report)
    _fixed(report["paired"], rows, grades)
    # Count per-person changes separately from pooled attributes.
    report["people"] = {
        direction: sorted(set().union(*(report["paired"][k][direction] for k in CUES)))
        for direction in ("gained", "lost")
    }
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
