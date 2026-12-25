"""Offline paired audit of two readers using randomized, separately collected labels."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.score_holdout42 import classify as classify_previous
from scripts.score_holdout42 import metrics

VERSIONS = ("v42", "v43")
CUES = ("hair", "top", "glasses", "tie", "short", "skirt")


def classify(row):
    """The old caption scorer requires binary glasses. Restore abstentions before counting."""
    parts = [line.split() for line in row["labels"]]
    votes = Counter(line[2] for line in parts)
    if "x" not in votes:
        return classify_previous(row)
    if votes.keys() - {"x", "y", "n"}:
        raise ValueError("Unknown eyewear label")
    for line in parts:
        if line[2] == "x":
            line[2] = "n"
    result = classify_previous(dict(row, labels=[" ".join(line) for line in parts]))
    if max(votes["y"], votes["n"]) < 2:
        result["reference"]["glasses"] = None
        for key in ("caption", "v41", "v42"):
            result[key]["matches"]["glasses"] = None
    return result


def tally(seq):
    rows = list(seq)
    return [rows.count(True), len(rows) - rows.count(None)]


def visual(row, ref):
    """Pool each rater once per swatch. Never credit a missing prediction."""
    result = {v: {} for v in VERSIONS}
    ballots = row["votes"]
    for v in VERSIONS:
        if len(ballots[v]) != 3 or any(len(s) != 2 or set(s) - set("ynx") for s in ballots[v]):
            raise ValueError("Three two-field color assessments required")
    for j, key in enumerate(("hair", "top")):
        for v in VERSIONS:
            if not ref[key]:
                result[v][key] = None
            elif not row.get(v):
                result[v][key] = False
            else:
                equal = row.get("v42", {}).get(key) == row.get("v43", {}).get(key)
                answers = [
                    s[j]
                    for i, s in enumerate(ballots[v])
                    if not equal or ballots["v42"][i][j] == ballots["v43"][i][j]
                ]
                result[v][key] = (
                    True if answers.count("y") >= 2 else False if answers.count("n") >= 2 else None
                )
    return result


def grade(row):
    # Reuse the previous consensus and locked caption/HSV bins.
    old = classify(row)
    current = classify(dict(row, v42=row.get("v43", {})))
    ref = old["reference"]
    swatches = visual(row, ref)
    result = dict(code=row["code"], rank=row["rank"], reference=ref, caption=old["caption"])
    for version, record in zip(VERSIONS, (old, current), strict=True):
        match = record["v42"]["matches"]
        v = dict(match, **swatches[version])
        for name, cues in (("both", CUES[:2]), ("all", CUES)):
            v[name] = None if any(v[k] is None for k in cues) else all(v[k] for k in cues)
        v["fixed"] = match["both"]
        result[version] = v
    return result


def totals(grades):
    out = {}
    for key in (*CUES, "both", "all", "fixed", "full"):
        subset = [r for r in grades if all(r[v][key] is not None for v in VERSIONS)]
        scores = {v: tally(r[v][key] for r in subset) for v in VERSIONS}
        scores["gained"] = [r["code"] for r in subset if not r["v42"][key] and r["v43"][key]]
        scores["lost"] = [r["code"] for r in subset if r["v42"][key] and not r["v43"][key]]
        if key in (*CUES[2:], "full"):
            for v in VERSIONS:
                scores[v + "_positive"] = tally(r[v][key] for r in subset if r["reference"][key])
                scores[v + "_negative"] = tally(
                    r[v][key] for r in subset if not r["reference"][key]
                )
        out[key] = scores
    return out


def decision(report):
    """Only nominate the candidate when gains span titles and both joint metrics hold."""
    pairs = report["paired"]

    def delta(k):
        return pairs[k]["v43"][0] - pairs[k]["v42"][0]

    by_title = {
        t: sum(m[k]["v43"][0] - m[k]["v42"][0] for k in CUES) for t, m in report["titles"].items()
    }
    change = sum(by_title.values())
    return dict(
        net=change,
        per_title=by_title,
        accept=(
            change > 0
            and sum(x > 0 for x in by_title.values()) >= 2
            and delta("both") >= 0
            and delta("all") >= 0
            and pairs["both"]["v43"][1] >= 30
            and pairs["all"]["v43"][1] >= 20
            and not report["candidate_errors"]
        ),
    )


def summarize(rows):
    if Counter(r["rank"] for r in rows) != Counter({t: 5 for t in range(21, 31)}):
        raise ValueError("Expected 5 per title for 21 through 30")
    for field in ("sha256", "code", "pixels"):
        if len({r[field] for r in rows}) != 50:
            raise ValueError("Duplicate " + field)
    grades = [grade(r) for r in rows]
    primary = metrics([classify(r) for r in rows])["caption"]
    report = dict(
        caption=primary,
        paired=totals(grades),
        titles={str(t): totals([g for g in grades if g["rank"] == t]) for t in range(21, 31)},
        failed=[r["code"] for r in rows if not r.get("v42")],
        candidate_errors=[r["code"] for r in rows if r.get("v42") and not r.get("v43")],
    )
    report["decision"] = decision(report)
    return report, grades


def verify_inputs(manifest, historical):
    if set(manifest["files"].values()) & set(historical):
        raise ValueError("Previously observed file")
    for f, digest in manifest["files"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed after freeze: " + f)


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
