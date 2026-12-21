"""Baseline для SemEval-2025 Task 9: TF-IDF + логистическая регрессия (ST1).

Предсказывает hazard-category / product-category из конкатенации title и text.
Метрика — официальная: среднее macro-F1 по hazard и product, где product-F1
считается только на строках с верно угаданной hazard (ошибка hazard обнуляет
вклад product).

ST1 рассчитывается на всех строках каждой выбранной выборки.

Запуск (из корня репозитория): uv run python -m food_hazard.baseline [--splits valid test]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COLUMNS = ("hazard-category", "product-category")


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"incidents_{split}.csv", index_col=0)
    df["input"] = df["title"].fillna("") + "\n" + df["text"].fillna("")
    return df


def compute_score(h_true, h_pred, p_true, p_pred):
    f1_h = f1_score(h_true, h_pred, average="macro")
    keep = h_pred == h_true
    f1_p = f1_score(p_true[keep], p_pred[keep], average="macro") if keep.any() else 0.0
    return (f1_h + f1_p) / 2, f1_h, f1_p


def main() -> None:
    ap = argparse.ArgumentParser(description="TF-IDF + LR baseline, ST1 (SemEval-2025 Task 9)")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["valid", "test"],
                    help="Evaluate every row of the selected splits (default: valid and test)")
    args = ap.parse_args()

    train = load("train")
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train["input"])

    # OneVsRest + liblinear: разреженные веса на класс. Мультиклассовые солверы
    # (lbfgs/newton-cd) держат плотную матрицу n_classes x n_features. liblinear
    # удалён в sklearn 1.12 — версия запинена в pyproject.
    models = {}
    for col in COLUMNS:
        clf = OneVsRestClassifier(
            LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000)
        )
        clf.fit(x_train, train[col])
        models[col] = clf
    print(f"features: {len(vectorizer.get_feature_names_out())} (title+text, 1-2 grams, min_df=2)")

    for split in args.splits:
        df = load(split)
        x = vectorizer.transform(df["input"])
        preds = {col: models[col].predict(x) for col in COLUMNS}
        score, f1_h, f1_p = compute_score(
            df["hazard-category"], preds["hazard-category"],
            df["product-category"], preds["product-category"],
        )
        print(
            f"{split}: n={len(df)}  ST1={score:.5f} (haz={f1_h:.5f} prod={f1_p:.5f})"
        )


if __name__ == "__main__":
    main()
