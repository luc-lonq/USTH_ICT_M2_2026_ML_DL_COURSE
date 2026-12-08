# customer-churn-mlops

Baseline customer churn classifier (telecom, synthetic data), organised as a Python project.
A Logistic Regression is trained inside a Scikit-learn pipeline (imputation, scaling, one-hot encoding),
and the whole fitted pipeline is saved with joblib.

## Project structure

```text
customer-churn-mlops/
├── data/raw/          # churn.csv, generated on first run (not versioned)
├── notebooks/         # exploration notebook (Lab 1)
├── src/
│   ├── data.py        # generate / load the dataset
│   ├── features.py    # feature lists + preprocessing pipeline
│   ├── train.py       # split, train, save the pipeline, print metrics
│   └── evaluate.py    # accuracy, precision, recall, F1, ROC-AUC
├── models/            # churn_pipeline.joblib
├── tests/             # pytest tests
├── requirements.txt
└── README.md
```

## Setup

```bash
cd customer-churn-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m src.train
python -m pytest
```

## Use the saved model

```python
import joblib
import pandas as pd

model = joblib.load("models/churn_pipeline.joblib")
customer = pd.DataFrame([{
    "age": 35, "tenure_months": 3, "monthly_charges": 95.0,
    "contract": "Month-to-month", "internet_service": "Fiber optic",
    "payment_method": "Electronic check", "paperless_billing": "Yes",
}])
print(model.predict_proba(customer)[:, 1])
```

