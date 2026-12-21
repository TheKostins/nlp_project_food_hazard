"""Print SemEval-2025 Task 9 ST1 verification metrics as JSON.

Run from the repo root: python -m food_hazard.evaluate
"""

import json

from food_hazard.data import read_pairs
from food_hazard.metrics import score

GOLD = "data/incidents_test.csv"
ST1_PREDICTIONS = "predictions/st1_final.csv"
EXPECTED_IDS = list(range(997))


def st1_predictions():
    gold = read_pairs(GOLD, "", "hazard-category", "product-category", EXPECTED_IDS)
    pred = read_pairs(ST1_PREDICTIONS, "index", "hazard-category", "product-category", EXPECTED_IDS)
    return gold, pred


def main():
    gold, pred = st1_predictions()
    print(json.dumps({"st1": score(gold, pred)}, indent=2))


if __name__ == "__main__":
    main()
