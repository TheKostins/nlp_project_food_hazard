"""Task 9 metrics: hazard macro-F1 plus conditional product macro-F1."""

from sklearn.metrics import f1_score


def _macro_f1(gold_labels, pred_labels):
    labels = sorted(set(gold_labels) | set(pred_labels))
    return float(f1_score(gold_labels, pred_labels, labels=labels, average="macro", zero_division=0))


def score(gold, pred):
    """Score (hazard, product) tuple lists; macro-F1 over the observed union."""
    if not gold:
        raise ValueError("gold must not be empty")
    if len(gold) != len(pred):
        raise ValueError("gold and pred lengths differ")

    hazard_gold = [g[0] for g in gold]
    hazard_pred = [p[0] for p in pred]
    hazard_correct = [g[0] == p[0] for g, p in zip(gold, pred)]
    hazard_f1 = _macro_f1(hazard_gold, hazard_pred)

    hazard_correct_count = sum(hazard_correct)
    if hazard_correct_count:
        idx = [i for i, ok in enumerate(hazard_correct) if ok]
        product_f1 = _macro_f1([gold[i][1] for i in idx], [pred[i][1] for i in idx])
    else:
        product_f1 = 0.0
    product_f1_all = _macro_f1([g[1] for g in gold], [p[1] for p in pred])

    both_correct = sum(
        1 for ok, g, p in zip(hazard_correct, gold, pred) if ok and g[1] == p[1]
    )
    return {
        "n": len(gold),
        "hazard_correct": hazard_correct_count,
        "both_correct": both_correct,
        "hazard_f1": hazard_f1,
        "product_f1": product_f1,
        "product_f1_all": product_f1_all,
        "score": (hazard_f1 + product_f1) / 2.0,
    }
