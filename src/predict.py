"""Load the trained model and score new order-line feature records."""

import joblib
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, LATE_FEATURE_COLUMNS, LATE_MODEL_PATH, MODEL_PATH


def load_model(path=MODEL_PATH, train_command="python -m src.train_model"):
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {path}. "
            f"Run `{train_command}` first."
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"Model artifact has an unsupported format: {path}")
    return artifact


def predict_loss_risk(frame: pd.DataFrame, artifact=None) -> pd.DataFrame:
    """Return loss probability and a screening decision for each feature row."""
    model = artifact if artifact is not None else load_model()
    missing = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(missing)}")

    probabilities = model["pipeline"].predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    threshold = float(model.get("threshold", 0.5))
    return pd.DataFrame(
        {
            "loss_probability": probabilities,
            "high_loss_risk": probabilities >= threshold,
        },
        index=frame.index,
    )


def predict_late_risk(frame: pd.DataFrame, artifact=None) -> pd.DataFrame:
    """Return a late-delivery score and flag for each order line before shipping."""
    model = (
        artifact
        if artifact is not None
        else load_model(LATE_MODEL_PATH, "python -m src.train_late_delivery")
    )
    missing = sorted(set(LATE_FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(missing)}")

    scores = model["pipeline"].predict_proba(frame[LATE_FEATURE_COLUMNS])[:, 1]
    return pd.DataFrame(
        {"late_score": scores, "high_late_risk": scores >= model["threshold"]},
        index=frame.index,
    )
