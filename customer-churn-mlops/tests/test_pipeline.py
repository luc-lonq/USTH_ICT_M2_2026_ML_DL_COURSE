import joblib

from src.data import generate_churn_data
from src.features import split_features_target
from src.train import build_model


def test_data_is_deterministic():
    assert generate_churn_data().equals(generate_churn_data())


def test_pipeline_fits_saves_and_handles_unknown_category(tmp_path):
    X, y = split_features_target(generate_churn_data(n_samples=300))
    model = build_model().fit(X, y)

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)

    new = X.head(2).copy()
    new["payment_method"] = "Crypto"
    assert loaded.predict(new).shape == (2,)
