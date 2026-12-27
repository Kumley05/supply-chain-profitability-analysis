"""Train and evaluate a late-delivery classifier using pre-shipping fields only."""

import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing import (
    LATE_CATEGORICAL_FEATURES,
    LATE_COLUMN,
    LATE_FEATURE_COLUMNS,
    LATE_MODEL_PATH,
    LATE_REPORT_PATH,
    SANITIZED_DATA_PATH,
    load_dataset,
)
from src.train_model import build_pipeline

THRESHOLD = 0.5


def train_late_delivery_model(data_path=SANITIZED_DATA_PATH) -> dict:
    """Cross-validate by customer, then fit the saved model on every row."""
    frame = load_dataset(data_path)
    features = frame[LATE_FEATURE_COLUMNS]
    target = frame[LATE_COLUMN].astype("int8")

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    folds = []
    for train, test in splitter.split(features, target, groups=frame["Customer Key"]):
        y_train, y_test = target.iloc[train], target.iloc[test]
        pipeline = build_pipeline(LATE_CATEGORICAL_FEATURES)
        pipeline.fit(features.iloc[train], y_train)
        scores = pipeline.predict_proba(features.iloc[test])[:, 1]
        predictions = scores >= THRESHOLD

        # Reference point: score each line by its shipping mode's late rate alone.
        mode_rates = y_train.groupby(features["Shipping Mode"].iloc[train]).mean()
        mode_scores = features["Shipping Mode"].iloc[test].map(mode_rates)
        folds.append(
            {
                "roc_auc": roc_auc_score(y_test, scores),
                "average_precision": average_precision_score(y_test, scores),
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "majority_accuracy": max(y_test.mean(), 1 - y_test.mean()),
                "shipping_mode_only_roc_auc": roc_auc_score(
                    y_test, mode_scores.fillna(y_train.mean())
                ),
            }
        )

    metrics = {
        "target": f"{LATE_COLUMN} = 1",
        "population": "all order lines",
        "split": "mean of stratified four-fold group split by pseudonymous customer",
        "features": LATE_FEATURE_COLUMNS,
        "rows": int(len(frame)),
        "late_rate": float(target.mean()),
        **{name: float(np.mean([fold[name] for fold in folds])) for name in folds[0]},
    }

    pipeline = build_pipeline(LATE_CATEGORICAL_FEATURES).fit(features, target)
    LATE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "features": LATE_FEATURE_COLUMNS,
            "threshold": THRESHOLD,
        },
        LATE_MODEL_PATH,
    )
    LATE_REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_late_delivery_model(), indent=2))
