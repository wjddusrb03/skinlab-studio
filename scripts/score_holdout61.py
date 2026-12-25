"""Paired 5.0 and 6.1 assessment with the six-feature test plus detection safeguards."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_holdout42 import family, metrics
from scripts.score_holdout43 import CUES, classify, decision, grade, totals

RANKS = (8, 11, 13, 16, 21, 23, 26, 28, 34, 58)
VERSIONS = ("v50", "v61")


def _legacy(row):
    """Adapt both revisions to the immutable slots in the 4.3 evaluator."""
    return dict(
        row,
        v42=row.get("v50", {}),
        v43=row.get("v61", {}),
        votes={"v42": row["votes"]["v50"], "v43": row["votes"]["v61"]},
    )


def _names(node):
    if not isinstance(node, dict):
        return node
    return {key.replace("v43", "v61").replace("v42", "v50"): _names(v) for key, v in node.items()}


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
            "v50": [sum(old.values()), len(old)],
            "v61": [sum(new.values()), len(new)],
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
        k: pairs[k]["v61_positive"][0] - pairs[k]["v50_positive"][0]
        for k in ("tie", "short", "skirt")
    }
    rule["wearers"] = gains
    rule["joint_gain"] = pairs["all"]["v61"][0] - pairs["all"]["v50"][0]
    rule["glasses_gain"] = pairs["glasses"]["v61_positive"][0] - pairs["glasses"]["v50_positive"][0]
    rule["hair_gain"] = pairs["hair"]["v61"][0] - pairs["hair"]["v50"][0]
    rule["accept"] = (
        rule["glasses_gain"] >= 0
        and rule["previous_rule"]
        and min(gains.values()) >= 0
        and pairs["hair"]["v61"][0] >= pairs["hair"]["v50"][0]
        and gains["short"] > 0
        and pairs["short"]["v61_negative"][0] >= pairs["short"]["v50_negative"][0]
        and pairs["short"]["v61_positive"][1] >= 5
        and pairs["short"]["v61_negative"][1] >= 20
        and not report["failed"]
        and pairs["glasses"]["v61"][0] >= pairs["glasses"]["v50"][0]
        and pairs["top"]["v61"][0] >= pairs["top"]["v50"][0]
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
        failed=[r["code"] for r in rows if not r.get("v50")],
        candidate_errors=[r["code"] for r in rows if r.get("v50") and not r.get("v61")],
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
    report["framing_groups"] = {
        key: _names(totals([g for g in grades if g["reference"]["full"] is flag]))
        for key, flag in [("full", True), ("partial", False)]
    }
    ribbons(report, rows)
    report["accessories"] = accessories(rows, "local61")
    report["prior_accessories"] = accessories(rows, "local60")
    protect_details(report)
    return report, [_names(g) for g in grades]


def ribbons(report, rows):
    """Report bows separately from the six legacy metrics. Use the same color votes for identical swatches."""
    by_version = {}
    for v, key in [("v50", "bow50"), ("v60", "bow60"), ("v61", "bow")]:
        groups = {k: [] for k in ("hit", "miss", "extra", "absent", "skip")}
        for row in rows:
            votes = row["bow_votes"]
            if len(votes) != 3 or not set(votes) <= {"y", "n", "x"}:
                raise ValueError("Three independent bow labels required")
            state = "skip"
            if votes.count("y") >= 2:
                state = "hit" if row.get(key) else "miss"
            elif votes.count("n") >= 2:
                state = "extra" if row.get(key) else "absent"
            groups[state].append(row["code"])
        by_version[v] = groups
    report["bows"] = by_version
    rule = report["decision"]
    a, b = by_version["v50"], by_version["v61"]
    rule["bow_gain"] = len(b["hit"]) - len(a["hit"])
    rule["bow_fp_delta"] = len(b["extra"]) - len(a["extra"])
    rule["six_pass"] = rule["accept"]
    rule["accept"] = (
        rule["six_pass"]
        and rule["bow_gain"] > 0
        and rule["bow_fp_delta"] <= 0
        and len(a["hit"]) + len(a["miss"]) >= 4
    )
    interim = []
    for row in rows:
        mid = row.get("v60", {})
        match = next(
            (
                v
                for v in VERSIONS
                if all(mid.get(k) == row.get(v, {}).get(k) for k in ("hair", "top"))
            ),
            None,
        )
        if match is None and "v60" in row["votes"]:
            match = "v60"
        if match is None:
            raise ValueError("Cannot transfer votes across different colors")
        interim.append(
            grade(
                dict(
                    _legacy(row),
                    v43=mid,
                    votes={"v42": row["votes"]["v50"], "v43": row["votes"][match]},
                )
            )
        )
    report["interim"] = {
        k: {
            part.replace("v43", "v60"): val
            for part, val in metrics.items()
            if part.startswith("v43")
        }
        for k, metrics in totals(interim).items()
    }


def protect_details(report):
    gates = {}
    for key in ("glove", "bare", "rolled"):
        old, new = (report[k][key] for k in ("prior_accessories", "accessories"))
        support = len(old["hit"]) + len(old["miss"])
        gain = len(new["hit"]) - len(old["hit"])
        extra = len(new["extra"]) - len(old["extra"])
        ok = extra <= 0 and gain >= 0
        gates[key] = dict(support=support, gain=gain, fp_delta=extra, passed=ok)
    rule = report["decision"]
    rule["accuracy_delta"] = {
        k: report["paired"][k]["v61"][0] - report["interim"][k]["v60"][0] for k in ("tie", "short")
    }
    rule["before_details"] = rule["accept"]
    rule["details"] = gates
    prior = report["bows"]["v60"]
    latest = report["bows"]["v61"]
    rule["bow_gain_since60"] = len(latest["hit"]) - len(prior["hit"])
    rule["bow_fp_since60"] = len(latest["extra"]) - len(prior["extra"])
    rule["improved_detail"] = any(
        gates[k]["gain"] > 0 or gates[k]["fp_delta"] < 0 for k in ("glove", "bare", "rolled")
    )
    rule["accept"] = bool(
        rule["before_details"]
        and all(x["passed"] for x in gates.values())
        and rule["improved_detail"]
        and min(rule["accuracy_delta"].values()) >= 0
        and rule["bow_gain_since60"] >= 0
        and rule["bow_fp_since60"] <= 0
    )


def accessories(rows, field):
    """Score direct design flags separately. Old schemas could not express some flags."""
    result = {}
    for i, name in enumerate(("compact", "rolled", "glove", "bare")):
        groups = {k: [] for k in ("hit", "miss", "extra", "absent", "skip")}
        for r in rows:
            votes = r["accessory_votes"]
            if len(votes) != 3 or any(len(v) != 4 or set(v) - set("ynx") for v in votes):
                raise ValueError("Independent garment labels expected")
            column = [v[i] for v in votes]
            detail = r.get(field, {})
            flag = bool(detail.get("compact")) if i == 0 else bool(detail.get("ends", {}).get(name))
            status = "skip"
            if column.count("y") >= 2:
                status = "hit" if flag else "miss"
            elif column.count("n") >= 2:
                status = "extra" if flag else "absent"
            groups[status].append(r["code"])
        result[name] = groups
    return result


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
