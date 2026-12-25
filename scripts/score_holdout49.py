"""Paired 4.7 and 4.9 assessment with the six-feature test plus detection safeguards."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_holdout42 import family, metrics
from scripts.score_holdout43 import CUES, classify, decision, grade, totals

RANKS = (1, 2, 4, 7, 10, 12, 13, 15, 16, 17)
VERSIONS = ("v47", "v49")


def _legacy(row):
    """Adapt both revisions to the immutable slots in the 4.3 evaluator."""
    return dict(
        row,
        v42=row.get("v47", {}),
        v43=row.get("v49", {}),
        votes={"v42": row["votes"]["v47"], "v43": row["votes"]["v49"]},
    )


def _names(node):
    if not isinstance(node, dict):
        return node
    return {key.replace("v43", "v49").replace("v42", "v47"): _names(v) for key, v in node.items()}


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
            "v47": [sum(old.values()), len(old)],
            "v49": [sum(new.values()), len(new)],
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
        k: pairs[k]["v49_positive"][0] - pairs[k]["v47_positive"][0]
        for k in ("tie", "short", "skirt")
    }
    rule["wearers"] = gains
    rule["joint_gain"] = pairs["all"]["v49"][0] - pairs["all"]["v47"][0]
    rule["glasses_gain"] = pairs["glasses"]["v49_positive"][0] - pairs["glasses"]["v47_positive"][0]
    rule["accept"] = (
        rule["glasses_gain"] >= 0
        and rule["previous_rule"]
        and min(gains.values()) >= 0
        and sum(gains.values()) > 0
        and rule["joint_gain"] > 0
    )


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
        failed=[r["code"] for r in rows if not r.get("v47")],
        candidate_errors=[r["code"] for r in rows if r.get("v47") and not r.get("v49")],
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
    # The 4.8 release never changed 4.7 colors. Share votes only if the chips match.
    interim = []
    for r in rows:
        if any(r.get("v47", {}).get(k) != r.get("v48", {}).get(k) for k in ("hair", "top")):
            raise ValueError("4.8 swatches must match 4.7")
        interim.append(grade(_legacy(dict(r, v47=r.get("v48", {})))))
    other = _names(totals(interim))
    report["intermediate"] = {
        k: {"v48": scores["v47"], "v49": scores["v49"]} for k, scores in other.items()
    }
    report["framing_groups"] = {
        key: _names(totals([g for g in grades if g["reference"]["full"] is flag]))
        for key, flag in [("full", True), ("partial", False)]
    }
    rule = report["decision"]
    rule["net_since48"] = sum(other[k]["v49"][0] - other[k]["v47"][0] for k in CUES)
    rule["joint_since48"] = other["all"]["v49"][0] - other["all"]["v47"][0]
    rule["accept"] = rule["accept"] and min(rule["net_since48"], rule["joint_since48"]) >= 0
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
