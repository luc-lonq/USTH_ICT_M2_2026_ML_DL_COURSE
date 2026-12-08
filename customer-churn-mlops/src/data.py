"""Dataset generation and loading."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "churn.csv"


def generate_churn_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a deterministic, synthetic telecom churn dataset."""
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 80, n_samples)
    tenure = rng.integers(0, 73, n_samples)
    monthly_charges = np.clip(rng.normal(70, 22, n_samples), 18, 130)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.50, 0.15]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples, p=[0.35, 0.15, 0.25, 0.25]
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])

    # Synthetic churn mechanism: month-to-month contracts and short tenure
    # increase churn probability. This is a teaching dataset, not real evidence.
    logit = (
        -1.35
        + 1.05 * (contract == "Month-to-month")
        - 0.035 * tenure
        + 0.012 * (monthly_charges - 70)
        + 0.30 * (payment_method == "Electronic check")
        + 0.18 * (internet_service == "Fiber optic")
        + 0.15 * (paperless_billing == "Yes")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    df = pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges.round(2),
        "contract": contract,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "churn": churn
    })

    # Introduce a small number of missing feature values for data-quality work.
    for col in ["monthly_charges", "internet_service", "payment_method"]:
        mask = rng.random(n_samples) < 0.025
        df.loc[mask, col] = np.nan

    return df


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, generating it first if it does not exist yet."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_churn_data().to_csv(path, index=False)
    return pd.read_csv(path)
