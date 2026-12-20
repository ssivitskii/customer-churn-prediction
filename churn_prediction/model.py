"""Data loading, training, evaluation and inference for the customer churn model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_customer_churn.csv"
DEFAULT_MODEL_PATH = Path("models/churn_model.joblib")
RANDOM_STATE = 42
THRESHOLD = 0.5

ID_COLUMN = "customerID"
TARGET = "Churn"
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]  # fmt: skip
FEATURES = NUMERIC + CATEGORICAL


@dataclass
class TrainResult:
    model: Pipeline
    cv_roc_auc: np.ndarray
    test_roc_auc: float
    test_average_precision: float
    test_churn_rate: float
    report: str
    confusion: np.ndarray


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw customer records and return the model's feature columns."""
    if df.empty:
        raise ValueError("No customer records found")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    X = df[FEATURES].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col].astype(str).str.strip().replace("", np.nan), errors="coerce")
    # New customers (tenure 0) have not been billed yet: TotalCharges is blank in the source data.
    X.loc[X["TotalCharges"].isna() & (X["tenure"] == 0), "TotalCharges"] = 0.0

    bad = [c for c in NUMERIC if X[c].isna().any()]
    if bad:
        raise ValueError(f"Non-numeric or empty values in: {', '.join(bad)}")
    for col in CATEGORICAL:
        X[col] = X[col].astype(str).str.strip()
    return X


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    y = (df[TARGET] == "Yes").astype(int).rename("churn")
    return prepare_features(df), y


def build_model() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    # Balanced class weights: churners are ~27% of customers, and missing one costs more than a false alarm.
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def train(test_size: float = 0.2, data_path: Path = DATA_PATH) -> TrainResult:
    """Fit on a stratified train split and evaluate on the held-out test split."""
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    model = build_model()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    return TrainResult(
        model=model,
        cv_roc_auc=cv_roc_auc,
        test_roc_auc=roc_auc_score(y_test, proba),
        test_average_precision=average_precision_score(y_test, proba),
        test_churn_rate=float(y_test.mean()),
        report=classification_report(y_test, y_pred, target_names=["stay", "churn"]),
        confusion=confusion_matrix(y_test, y_pred),
    )


def save(model: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m churn_prediction train` first.")
    return joblib.load(path)


def predict(model: Pipeline, customers: pd.DataFrame) -> pd.DataFrame:
    """Return churn probability and Yes/No prediction for each customer, in input order."""
    proba = model.predict_proba(prepare_features(customers))[:, 1]
    result = pd.DataFrame({"churn_probability": proba.round(3), "churn": np.where(proba >= THRESHOLD, "Yes", "No")})
    if ID_COLUMN in customers.columns:
        result.insert(0, ID_COLUMN, customers[ID_COLUMN].to_numpy())
    return result
