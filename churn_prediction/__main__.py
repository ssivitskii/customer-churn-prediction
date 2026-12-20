"""Command-line interface: `python -m churn_prediction {train,predict}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import model as m


def cmd_train(args: argparse.Namespace) -> int:
    result = m.train()
    m.save(result.model, args.model_path)

    print(f"5-fold CV ROC-AUC (train split): {result.cv_roc_auc.mean():.3f} ± {result.cv_roc_auc.std():.3f}")
    print(f"Test ROC-AUC: {result.test_roc_auc:.3f}")
    print(f"Test PR-AUC:  {result.test_average_precision:.3f} (churn rate {result.test_churn_rate:.3f})\n")
    print(f"Classification report at threshold {m.THRESHOLD}:")
    print(result.report)
    print("Confusion matrix (rows = true, columns = predicted; stay, churn):")
    print(result.confusion)
    print(f"\nModel saved to {args.model_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    try:
        model = m.load(args.model_path)
        customers = pd.read_csv(args.customers, dtype=str, keep_default_na=False)
        result = m.predict(model, customers)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Predictions for {len(result)} customers saved to {args.output}")
    else:
        print(result.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn_prediction", description="Telco customer churn prediction")
    parser.add_argument("--model-path", type=Path, default=m.DEFAULT_MODEL_PATH, help="where the model is stored")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="train the model and print evaluation metrics").set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="predict churn for customers in a CSV file")
    p.add_argument("customers", type=Path, help="CSV with the same columns as the training data (Churn optional)")
    p.add_argument("-o", "--output", type=Path, help="save predictions to this CSV instead of printing them")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
