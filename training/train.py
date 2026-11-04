import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import yaml

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, accuracy_score, roc_auc_score, make_scorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/raw/breast_cancer.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--model-version", default="1.0.0")
    args = parser.parse_args()

    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    seed = params["seed"]
    test_size = params["training"]["test_size"]
    cv_folds = params["training"]["cv_folds"]

    data = pd.read_csv(args.data_path)

    if "target" not in data.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    X = data.drop(columns=["target"])
    y = (data["target"] == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    model_params = params["models"]

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=model_params["logistic_regression"]["max_iter"],
                class_weight=model_params["logistic_regression"]["class_weight"],
                C=model_params["logistic_regression"]["C"],
                random_state=seed
            ))
        ]),

        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=model_params["random_forest"]["n_estimators"],
                max_depth=model_params["random_forest"]["max_depth"],
                class_weight=model_params["random_forest"]["class_weight"],
                random_state=seed,
                n_jobs=-1
            ))
        ])
    }

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=seed
    )

    scoring = {
        "recall": make_scorer(recall_score, pos_label=1),
        "accuracy": "accuracy",
        "roc_auc": "roc_auc"
    }

    results = {}

    print("\nStarting model comparison...\n")

    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        results[name] = {
            "mean_cv_recall": float(scores["test_recall"].mean()),
            "mean_cv_accuracy": float(scores["test_accuracy"].mean()),
            "mean_cv_roc_auc": float(scores["test_roc_auc"].mean())
        }

        print(name)
        print("Mean CV Malignant Recall:", results[name]["mean_cv_recall"])
        print("Mean CV Accuracy:", results[name]["mean_cv_accuracy"])
        print("Mean CV ROC AUC:", results[name]["mean_cv_roc_auc"])
        print()

    best_name = max(
        results,
        key=lambda name: results[name]["mean_cv_recall"]
    )

    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "malignant_recall": float(
            recall_score(y_test, predictions, pos_label=1)
        ),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        )
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, output_dir / "model.joblib")

    metrics = {
        "selected_model": best_name,
        "cross_validation": results,
        "test_metrics": test_metrics
    }

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    model_card = {
        "model_version": args.model_version,
        "model_family": best_name,
        "feature_names": list(X.columns),
        "metrics": test_metrics,
        "seed": seed,
        "scikit_learn_version": sklearn.__version__
    }

    with open(output_dir / "model_card.json", "w") as file:
        json.dump(model_card, file, indent=4)

    print("Selected Model:", best_name)
    print("\nTest Set Metrics:")
    print(json.dumps(test_metrics, indent=4))
    print("\nModel files saved in:", output_dir)

    if test_metrics["malignant_recall"] < 0.95:
        print("\nERROR: Malignant recall is below 0.95.")
        sys.exit(1)

    print("\nSUCCESS: Malignant recall requirement achieved.")


if __name__ == "__main__":
    main()