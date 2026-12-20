from pathlib import Path

import pandas as pd
import pytest

from churn_prediction import model as m
from churn_prediction.__main__ import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "customers.csv"

BASE_CUSTOMER = {
    "customerID": "TEST-0001", "gender": "Female", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "PaperlessBilling": "Yes",
}  # fmt: skip


@pytest.fixture(scope="module")
def trained():
    return m.train()


def test_dataset_is_loaded_without_target_or_id():
    X, y = m.load_data()
    assert X.shape == (7043, len(m.FEATURES))
    assert m.TARGET not in X.columns and m.ID_COLUMN not in X.columns
    assert X[m.NUMERIC].notna().all().all()
    assert 0.25 < y.mean() < 0.28


def test_ranking_quality(trained):
    assert trained.test_roc_auc >= 0.8
    assert trained.cv_roc_auc.mean() >= 0.8
    assert trained.test_average_precision > 2 * trained.test_churn_rate


def test_risky_customer_scores_higher_than_loyal_one(trained):
    risky = {**BASE_CUSTOMER, "tenure": "2", "Contract": "Month-to-month", "InternetService": "Fiber optic",
             "PaymentMethod": "Electronic check", "MonthlyCharges": "85", "TotalCharges": "170"}  # fmt: skip
    loyal = {**BASE_CUSTOMER, "tenure": "60", "Contract": "Two year", "InternetService": "DSL",
             "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": "55", "TotalCharges": "3300"}  # fmt: skip
    result = m.predict(trained.model, pd.DataFrame([risky, loyal]))
    assert list(result["churn"]) == ["Yes", "No"]
    assert result["churn_probability"].between(0, 1).all()


def test_predict_keeps_order_and_ids_and_handles_new_customer(trained):
    customers = pd.read_csv(EXAMPLES, dtype=str, keep_default_na=False)
    assert (customers["TotalCharges"].str.strip() == "").any()  # tenure-0 customer with blank TotalCharges
    result = m.predict(trained.model, customers)
    assert list(result[m.ID_COLUMN]) == list(customers[m.ID_COLUMN])


def test_rejects_empty_input(trained):
    with pytest.raises(ValueError, match="No customer records"):
        m.predict(trained.model, pd.read_csv(EXAMPLES).iloc[0:0])


def test_rejects_missing_column(trained):
    customers = pd.read_csv(EXAMPLES).drop(columns="Contract")
    with pytest.raises(ValueError, match="Contract"):
        m.predict(trained.model, customers)


@pytest.mark.parametrize("column, value", [("tenure", "abc"), ("MonthlyCharges", ""), ("TotalCharges", " ")])
def test_rejects_non_numeric_values(trained, column, value):
    customers = pd.read_csv(EXAMPLES, dtype=str, keep_default_na=False).iloc[[1]]  # tenure 34
    customers[column] = value
    with pytest.raises(ValueError, match=column):
        m.predict(trained.model, customers)


def test_cli_train_then_predict(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    assert main(["--model-path", str(model_path), "train"]) == 0
    assert model_path.exists()

    output = tmp_path / "out" / "predictions.csv"
    assert main(["--model-path", str(model_path), "predict", str(EXAMPLES), "-o", str(output)]) == 0
    predictions = pd.read_csv(output)
    assert list(predictions.columns) == [m.ID_COLUMN, "churn_probability", "churn"]
    assert len(predictions) == len(pd.read_csv(EXAMPLES))


def test_cli_predict_without_model(tmp_path, capsys):
    assert main(["--model-path", str(tmp_path / "missing.joblib"), "predict", str(EXAMPLES)]) == 1
    assert "Run `python -m churn_prediction train` first" in capsys.readouterr().err
