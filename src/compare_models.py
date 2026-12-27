"""Compare loss-prediction models on identical customer-grouped folds."""

import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    COMPARISON_REPORT_PATH,
    COMPLETE_STATUS,
    FEATURE_COLUMNS,
    PROFIT_COLUMN,
    SANITIZED_DATA_PATH,
    STATUS_COLUMN,
    load_dataset,
)
from src.train_model import build_pipeline

LEAK_COLUMN = "Profit ratio (leak)"


def encode_categories() -> ColumnTransformer:
    """Give tree models integer categories and pass numeric columns through."""
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer(
        [("categorical", encoder, CATEGORICAL_FEATURES)], remainder="passthrough"
    )


def boosted_trees():
    return make_pipeline(
        encode_categories(),
        HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, min_samples_leaf=50, random_state=42
        ),
    )


def compare_models(data_path=SANITIZED_DATA_PATH) -> dict:
    frame = load_dataset(data_path)
    completed = frame.loc[frame[STATUS_COLUMN].eq(COMPLETE_STATUS)].copy()
    target = completed[PROFIT_COLUMN].lt(0).astype("int8")
    # Deliberate mistake, included only to show what leakage looks like.
    completed[LEAK_COLUMN] = completed[PROFIT_COLUMN] / completed["Order Item Total"]

    candidates = [
        ("Always predict no loss", DummyClassifier(strategy="prior"), False),
        ("Logistic regression (current model)", build_pipeline(), False),
        (
            "Random forest",
            make_pipeline(
                encode_categories(),
                RandomForestClassifier(
                    n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42
                ),
            ),
            False,
        ),
        ("Gradient boosting", boosted_trees(), False),
        ("Gradient boosting with profit ratio added", boosted_trees(), True),
    ]
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    folds = list(splitter.split(completed, target, groups=completed["Customer Key"]))

    results = []
    for name, model, leaks in candidates:
        columns = FEATURE_COLUMNS + ([LEAK_COLUMN] if leaks else [])
        aucs, accuracies = [], []
        for train, test in folds:
            model.fit(completed[columns].iloc[train], target.iloc[train])
            scores = model.predict_proba(completed[columns].iloc[test])[:, 1]
            aucs.append(roc_auc_score(target.iloc[test], scores))
            accuracies.append(accuracy_score(target.iloc[test], scores >= 0.5))
        results.append(
            {
                "model": name,
                "roc_auc": float(np.mean(aucs)),
                "accuracy": float(np.mean(accuracies)),
                "uses_leaked_data": leaks,
            }
        )

    report = {
        "target": f"{PROFIT_COLUMN} < 0",
        "population": "COMPLETE order lines",
        "split": "mean of stratified four-fold group split by pseudonymous customer",
        "rows": int(len(completed)),
        "results": results,
    }
    COMPARISON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(compare_models(), indent=2))
