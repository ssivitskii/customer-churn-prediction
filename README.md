# Customer Churn Prediction

Predicts whether a telecom customer is about to leave (churn) from their account, services and
billing data, so retention offers can go to the customers most at risk.

The model is a scikit-learn pipeline: numeric features are standardised, categorical ones are
one-hot encoded, and a `LogisticRegression` with balanced class weights outputs a churn probability.
On cross-validation it ranks customers as well as gradient boosting (ROC-AUC 0.845 vs 0.836) while
staying simple and interpretable.

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache-2.0),
bundled in `data/telco_customer_churn.csv`: 7,043 customers, 19 features, 26.5% churned.

- **Customer:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account:** `tenure` (months), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- **Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`,
  `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`

`customerID` is not used as a feature. A blank `TotalCharges` is treated as 0 for new customers
(`tenure` = 0), who have not been billed yet.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Usage

Run the commands from the repository root.

Train the model (stratified 80/20 split, `random_state=42`) and print the metrics:

```bash
python -m churn_prediction train
```

```
5-fold CV ROC-AUC (train split): 0.846 ± 0.012
Test ROC-AUC: 0.842
Test PR-AUC:  0.633 (churn rate 0.265)
```

At the 0.5 threshold the model finds 78% of churners on the test split (recall), and half of the
customers it flags actually churn (precision 0.50). The model is saved to
`models/churn_model.joblib`; use `--model-path PATH` before the subcommand to change it.

Predict churn for customers in a CSV file with the same columns as the dataset (`Churn` is optional
and ignored):

```bash
python -m churn_prediction predict examples/customers.csv
```

```
customerID  churn_probability churn
7590-VHVEG              0.806   Yes
5575-GNVDE              0.118    No
9237-HQITU              0.854   Yes
7795-CFOCW              0.081    No
4472-LVYGI              0.247    No
```

Add `-o predictions.csv` to save the result to a file.

## Tests

```bash
python -m pytest
```

## Project structure

```
churn_prediction/
  model.py      # data loading and validation, training, evaluation, prediction
  __main__.py   # command-line interface
data/
  telco_customer_churn.csv
examples/
  customers.csv # sample input for `predict`
tests/
  test_churn.py
```
