"""Train the baseline churn model and save the fitted pipeline.

Run from the project root:  python -m src.train
"""
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_data
from src.evaluate import evaluate
from src.features import build_preprocessor, split_features_target

RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_pipeline.joblib"


def build_model() -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def main() -> None:
    X, y = split_features_target(load_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    model = build_model().fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Pipeline saved to {MODEL_PATH}")

    for threshold in (0.5, 0.3):
        metrics = evaluate(model, X_test, y_test, threshold)
        print(f"threshold={threshold}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
