"""Score anonymous reference reader captions against three blind annotations.

Consumes observations only. No network, model loading, design or rendering.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

# Limited to coarse families, deliberately ignoring lightness and saturation.
FAMILIES = {
    "black": "black ebony",
    "gray": "gray grey greyish grayish silver silvery charcoal",
    "white": "white ivory platinum",
    "yellow": "yellow blond blonde gold golden mustard",
    "orange": "orange ginger copper",
    "red": "red scarlet crimson burgundy maroon auburn reddish",
    "brown": "brown brownish chestnut chocolate brunette",
    "beige": "beige cream tan khaki camel",
    "green": "green teal olive mint emerald jade lime turquoise",
    "blue": "blue navy indigo cyan azure aqua cobalt denim",
    "purple": "purple violet lavender lilac mauve",
    "pink": "pink rose peach salmon coral magenta",
}
EYEWEAR = re.compile(r"\b(?:eye)?glasses\b|\bsunglasses\b|\bspectacles\b|\bshades\b", re.I)


def colors(phrase):
    tokens = set(re.findall("[a-z]+", phrase.lower()))
    return sorted(k for k, names in FAMILIES.items() if tokens.intersection(names.split()))


def first_color(phrase):
    for token in re.findall("[a-z]+", phrase.lower()):
        if found := colors(token):
            return found[0]
    return None


def consensus(annotations):
    """One vote per independent reader per color. Do not silently resolve ties."""
    if len(annotations) != 3:
        raise ValueError("Three separate observations required")
    hair, top, glasses = zip(*(value.split() for value in annotations), strict=True)

    def majority(group):
        count = Counter(c for item in group for c in set(item.split("/")))
        if not set(count) <= FAMILIES.keys() | {"x"}:
            raise ValueError("Unknown color label")
        return sorted(c for c, n in count.items() if n >= 2 and c != "x")

    if not set(glasses) <= {"y", "n"}:
        raise ValueError("Invalid eyewear label")
    return {"hair": majority(hair), "top": majority(top), "glasses": glasses.count("y") >= 2}


def evaluate(info, expected):
    predicted = {k: colors(info[k]) for k in ("hair", "top")}
    text = info["headwear"] + " " + info["accessory"]
    predicted["glasses"] = bool(EYEWEAR.search(text))
    matches = {
        k: bool(set(predicted[k]) & set(expected[k])) if expected[k] else None
        for k in ("hair", "top")
    }
    matches["glasses"] = expected["glasses"] == predicted["glasses"]
    matches["both"] = (
        matches["hair"] and matches["top"]
        if None not in (matches["hair"], matches["top"])
        else None
    )
    matches["both_first"] = (
        all(first_color(info[k]) in expected[k] for k in ("hair", "top"))
        if matches["both"] is not None
        else None
    )
    return {"predicted": predicted, "matches": matches}


def score(observations):
    seen = set()
    results = []
    for row in observations:
        key = row["code"]
        if key in seen:
            raise ValueError(f"Duplicate observation {key}")
        seen.add(key)
        reference = consensus(row["annotations"])
        results.append(
            {
                "code": key,
                "reference": reference,
                "before": evaluate(row["baseline"], reference),
                "after": evaluate(row["info"], reference),
            }
        )
    return results


def aggregate(results, stage="after"):
    totals = {}
    for name in ("hair", "top", "both", "both_first", "glasses"):
        tests = [r[stage]["matches"][name] for r in results]
        totals[name] = [tests.count(True), len(tests) - tests.count(None)]
    for label, flag in (("wearing", True), ("without", False)):
        subset = [r for r in results if r["reference"]["glasses"] is flag]
        totals[label] = [sum(r[stage]["matches"]["glasses"] for r in subset), len(subset)]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    results = score(json.loads(args.observations.read_text("utf-8")))
    for stage in ("before", "after"):
        print(stage, json.dumps(aggregate(results, stage)))


if __name__ == "__main__":
    main()
