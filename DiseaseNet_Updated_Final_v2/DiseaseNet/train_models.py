from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
from xgboost import XGBClassifier
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parent
MODEL_DIR, RESULT_DIR = ROOT / "models", ROOT / "results"
MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
SEED = 42

def load_heart():
    print("Fetching UCI Heart Disease data (internet required)...")
    dataset = fetch_ucirepo(id=45)
    X = dataset.data.features.copy()
    y = pd.to_numeric(dataset.data.targets.iloc[:, 0], errors="coerce")
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    y = (y > 0).astype(int)  # 0 = no disease; 1–4 = disease present
    return X, y, ["No disease", "Disease present"]

def load_breast():
    ds = load_breast_cancer(as_frame=True)
    X = ds.data.copy()
    # sklearn target 0=malignant, 1=benign; make malignant the positive class
    y = (ds.target == 0).astype(int)
    return X, y, ["Benign", "Malignant"]

def models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=SEED, n_jobs=4
        ),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True,
                   class_weight="balanced", random_state=SEED),
    }

def make_pipeline(X, estimator):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])

def main():
    warnings.filterwarnings("ignore")
    datasets = [
        ("heart", "Heart Disease", *load_heart()),
        ("breast_cancer", "Breast Cancer", *load_breast()),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for slug, title, X, y, class_names in datasets:
        print(f"\\n=== {title}: {len(X)} rows, {X.shape[1]} features ===")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=SEED
        )
        leaderboard, fitted = [], {}
        for name, estimator in models().items():
            pipe = make_pipeline(X_train, estimator)
            scores = cross_validate(
                pipe, X_train, y_train, cv=cv,
                scoring={"recall": "recall", "f1": "f1", "roc_auc": "roc_auc"},
                n_jobs=1, error_score="raise"
            )
            row = {
                "algorithm": name,
                "cv_recall": float(np.mean(scores["test_recall"])),
                "cv_f1": float(np.mean(scores["test_f1"])),
                "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
            }
            leaderboard.append(row)
            pipe.fit(X_train, y_train)
            fitted[name] = pipe
            print(name, row)

        # Choose by mean CV recall, then mean CV F1. This is a project criterion,
        # not a clinical recommendation.
        leaderboard.sort(key=lambda r: (r["cv_recall"], r["cv_f1"]), reverse=True)
        winner = leaderboard[0]["algorithm"]
        best = fitted[winner]
        pred = best.predict(X_test)
        proba = best.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        metrics = {
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, target_names=class_names, output_dict=True,
                zero_division=0
            ),
        }
        joblib.dump({
            "pipeline": best,
            "algorithm": winner,
            "feature_names": list(X.columns),
            "default_values": {str(k): float(v) for k, v in X_train.median(numeric_only=True).items()},
            "class_names": class_names,
            "dataset_name": title,
        }, MODEL_DIR / f"{slug}_best_model.joblib")
        pd.DataFrame(leaderboard).to_csv(RESULT_DIR / f"{slug}_leaderboard.csv", index=False)
        report = {
            "dataset": title,
            "selected_algorithm": winner,
            "selection_rule": "Highest mean 5-fold CV recall; tie-break by CV F1",
            "leaderboard": leaderboard,
            "held_out_test_metrics": metrics,
        }
        (RESULT_DIR / f"{slug}_metrics.json").write_text(json.dumps(report, indent=2))
        print(f"Selected model for {title}: {winner}")
        print("Held-out test metrics:", metrics)

    print("\\nDone. Models are in models/ and reports are in results/.")

if __name__ == "__main__":
    main()
