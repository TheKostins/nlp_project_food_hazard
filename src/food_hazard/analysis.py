"""Generate dataset statistics and per-class diagnostics from the saved predictions."""

import csv
import json
from collections import Counter
from pathlib import Path

from food_hazard.evaluate import st1_predictions
from food_hazard.metrics import score

LABELS = ("hazard-category", "product-category")


def read_dataset(split):
    with Path(f"data/incidents_{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def describe(rows, train_labels, train_pairs):
    labels = {}
    for key in LABELS:
        counts = Counter(row[key] for row in rows)
        unseen = counts.keys() - train_labels[key]
        labels[key] = {
            "unique": len(counts),
            "unseen_classes": len(unseen),
            "unseen_rows": sum(counts[label] for label in unseen),
        }
    summary = {"n": len(rows), "labels": labels}
    if train_pairs is not None:
        summary["overlap_rows"] = sum((r["title"], r["text"]) in train_pairs for r in rows)
    return summary


def per_class_metrics(pairs):
    gold, predicted, correct = Counter(), Counter(), Counter()
    for actual, guess in pairs:
        gold[actual] += 1
        predicted[guess] += 1
        if actual == guess:
            correct[actual] += 1
    for label in sorted(gold.keys() | predicted.keys()):
        tp = correct[label]
        fp, fn = predicted[label] - tp, gold[label] - tp
        yield label, gold[label], tp, fp, fn, 2 * tp / (2 * tp + fp + fn)


def class_rows(gold, pred):
    hazards = ((g[0], p[0]) for g, p in zip(gold, pred, strict=True))
    products = ((g[1], p[1]) for g, p in zip(gold, pred, strict=True) if g[0] == p[0])
    for field, pairs in (("hazard", hazards), ("product_conditional", products)):
        for row in per_class_metrics(pairs):
            yield "st1", field, *row


def main():
    train = read_dataset("train")
    labels = {key: {r[key] for r in train} for key in LABELS}
    seen = {(r["title"], r["text"]) for r in train}
    dataset = {"train": describe(train, labels, None)}
    for split in ("valid", "test"):
        dataset[split] = describe(read_dataset(split), labels, seen)

    gold, pred = st1_predictions()
    metrics = {"st1": score(gold, pred)}
    out = Path("results")
    out.mkdir(exist_ok=True)
    summary = json.dumps({"dataset": dataset, "test": metrics}, indent=2)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8", newline="\n")
    with (out / "classes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", "field", "label", "support", "tp", "fp", "fn", "f1"])
        writer.writerows(class_rows(gold, pred))


if __name__ == "__main__":
    main()
