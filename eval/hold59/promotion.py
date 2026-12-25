"""Combine the predeclared blind visual gate with the locked feature gate."""

import json
from pathlib import Path
import sys


def assess(records):
    def counts(v):
        return {
            feature: dict(
                hits=sorted(k for k in expected if records[k][v][feature]),
                extra=sorted(k for k in keys - expected if records[k][v][feature]),
                misses=sorted(k for k in expected if not records[k][v][feature]),
            )
            for feature, expected in {
                "rolled": {"U001", "U002", "U003", "U004"},
                "glove": {"U003", "U006"},
                "band": {"U002", "U005"},
            }.items()
        }

    assert set(records) == {
        f"{p}{i:03d}" for p, n in zip("UVL", [6, 4, 4]) for i in range(1, n + 1)
    }
    keys = {k for k in records if k.startswith("U")}
    a, b = counts("v58"), counts("v59")
    ok = (
        len(b["rolled"]["hits"]) >= 3
        and not b["rolled"]["extra"]
        and all(
            len(a[k]["hits"]) <= len(b[k]["hits"]) and len(a[k]["extra"]) >= len(b[k]["extra"])
            for k in a
        )
    )
    return dict(v58=a, v59=b, rare_pass=bool(ok))


def outcome(read):
    def tally(order, verdict, new):
        ballots = read(verdict)["votes"]
        groups = read(order)
        votes = {}
        assert len(groups) == 3 and set(groups) == set(ballots)
        for tag, options in groups.items():
            assert len(set(x[0] for x in options)) == len(options)
            for (k, a, b), letter in zip(options, ballots[tag], strict=True):
                assert {a, b} == {"5.8", "5.9"}
                side = votes.setdefault(k, {"5.8": 0, "5.9": 0, "X": 0})
                side[{"A": a, "B": b, "X": "X"}[letter]] += 1
        assert all(sum(v.values()) == 3 for v in votes.values())
        if new:
            changed = {k for k, v in read("new_cast").items() if v["changed"]}
            assert set(votes) == set(read("new_cast"))
        else:
            changed = {r["code"] for r in read("controls") if r["changed"]}
            assert set(votes) == changed
        return dict(
            votes=votes,
            changed=sorted(changed),
            wins=sorted(k for k in changed if votes[k]["5.9"] >= 2),
            losses=sorted(k for k in changed if votes[k]["5.8"] >= 2),
        )

    known = tally("variant_map", "visual", False)
    new = tally("new_variant_map", "new_verdict", True)
    detail = read("summary")["decision"]
    visual = len(new["wins"]) >= 3 and not (known["losses"] or new["losses"])
    stress = read("stress")
    assert assess(stress["records"]) == stress["score"]
    rare = stress["score"]["rare_pass"]
    return dict(
        rare_pass=rare,
        previous=known,
        fresh=new,
        visual_pass=bool(visual),
        recognition_pass=detail["accept"],
        eligible=bool(detail["accept"] and visual and rare),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    status = outcome(lambda k: json.loads((root / (k + ".json")).read_bytes()))
    (root / "promotion.json").write_text(json.dumps(status, indent=1), "utf8")
    print(status)
