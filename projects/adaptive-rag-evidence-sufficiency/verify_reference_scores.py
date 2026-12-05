"""Recalculate the published metrics from the saved, text-free score export."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


POLICIES = {
    "baseline": "Baseline",
    "sufficiency": "Sufficiency",
    "retrieval_matched": "Retrieval-matched",
}
EXPECTED_PER_HOP = {2: 313, 3: 76, 4: 84}
EXPECTED_PRIMARY = {"baseline": 95, "sufficiency": 74, "retrieval_matched": 102}


def main():
    scores = Path(__file__).resolve().parent / "reference/v6_scores.csv"
    questions = defaultdict(dict)
    with scores.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            hop, policy = int(row["hop_level"]), row["condition"]
            em, f1 = float(row["em"]), float(row["f1"])
            if not 0 <= f1 <= 1 or em not in (0, 1):
                raise SystemExit("Invalid reference score")
            policies = questions[hop, row["id"]]
            if policy in policies:
                raise SystemExit("Duplicate question–policy pair")
            policies[policy] = (em, f1)

    if Counter(hop for hop, _ in questions) != EXPECTED_PER_HOP:
        raise SystemExit("Unexpected question allocation")
    if any(policies.keys() != POLICIES.keys() for policies in questions.values()):
        raise SystemExit("Missing or unexpected policy")

    for scope, hops in (("Primary", (2, 3)), ("Four-hop stress", (4,)), ("All", (2, 3, 4))):
        print(scope)
        for policy, title in POLICIES.items():
            values = [policies[policy] for (hop, _), policies in questions.items() if hop in hops]
            correct = int(sum(em for em, _ in values))
            if scope == "Primary" and correct != EXPECTED_PRIMARY[policy]:
                raise SystemExit(f"Primary total differs from the report for {title}")
            print(f"  {title}: {correct}/{len(values)} EM ({correct / len(values):.2%}), "
                  f"mean F1 {mean(f1 for _, f1 in values):.2%}")


if __name__ == "__main__":
    main()
