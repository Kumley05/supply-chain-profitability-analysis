"""Train and evaluate a regularized order-line loss-risk classifier."""

import json

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    COMPLETE_STATUS,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PROFIT_COLUMN,
    REPORT_PATH,
    SANITIZED_DATA_PATH,
    STATUS_COLUMN,
    load_dataset,
)


def build_pipeline(categorical_features=CATEGORICAL_FEATURES) -> Pipeline:
    """Build a regularized logistic model with train-fitted preprocessing."""
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10),
                categorical_features,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )


def train_model(data_path=SANITIZED_DATA_PATH) -> dict:
    """Fit on completed rows; hold out a stratified transaction-level test set."""
    frame = load_dataset(data_path)
    completed = frame.loc[frame[STATUS_COLUMN].eq(COMPLETE_STATUS)].copy()
    if completed.empty:
        raise ValueError("No COMPLETE order lines are available for model training.")

    features = completed[FEATURE_COLUMNS]
    target = completed[PROFIT_COLUMN].lt(0).astype("int8")
    if target.nunique() != 2:
        raise ValueError("Training requires both profitable and loss-making examples.")

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_indices, test_indices = next(
        splitter.split(features, target, groups=completed["Customer Key"])
    )
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = target.iloc[train_indices], target.iloc[test_indices]
    train_customers = set(completed["Customer Key"].iloc[train_indices])
    test_customers = set(completed["Customer Key"].iloc[test_indices])
    if train_customers & test_customers:
        raise RuntimeError("Customer groups overlap between training and test data.")
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = probabilities >= 0.5
    metrics = {
        "target": "Order Profit Per Order < 0",
        "population": "COMPLETE order lines",
        "split": "stratified four-fold group split by pseudonymous customer (one fold)",
        "customer_overlap": len(train_customers & test_customers),
        "features": FEATURE_COLUMNS,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "test_loss_rate": float(y_test.mean()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "features": FEATURE_COLUMNS, "threshold": 0.5},
        MODEL_PATH,
    )
    REPORT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))