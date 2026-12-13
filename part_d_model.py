
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from sklearn.model_selection import train_test_split

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE

from sklearn.model_selection import cross_val_predict


# --------------------------------------------------
# PART D — CHURN MODEL
# Fixed assignment configuration
# --------------------------------------------------

SEED = 42

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# Shared data preparation
# --------------------------------------------------

def load_data():
    df = pd.read_csv(FEATURE_FILE)

    # Preserve original row order.
    df = df.copy()

    # Fill empty ticket counts before anything else.
    count_columns = ["tickets_90d", "high_priority_tickets"]
    df[count_columns] = df[count_columns].fillna(0)

    # Nine numeric candidate features and two categorical features.
    numeric_features = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]

    categorical_features = ["line", "contract"]
    candidates = numeric_features + categorical_features

    # Target.
    X = df[candidates].copy()
    y = df["churned"].astype(int).copy()

    # Encode before splitting, as required by the assignment.
    X = pd.get_dummies(
        X,
        columns=categorical_features,
        drop_first=True
    ).astype(float)

    return df, X, y


# --------------------------------------------------
# D1 — Train/test split and lazy baseline
# --------------------------------------------------

def task_d1(df, X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    train_rows = len(X_train)
    test_rows = len(X_test)

    train_churners = int(y_train.sum())
    test_churners = int(y_test.sum())

    # Lazy model predicts no churn for everyone.
    lazy_accuracy = float((y_test == 0).mean())
    lazy_recall = 0.0

    results = {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "train_churners": train_churners,
        "test_churners": test_churners,
        "lazy_accuracy": lazy_accuracy,
        "lazy_recall": lazy_recall,
    }

    output_file = OUTPUT_DIR / "split_and_baseline.json"
    output_file.write_text(json.dumps(results, indent=4))

    print("\nD1 — SPLIT AND BASELINE")
    print(json.dumps(results, indent=4))
    print(f"\nSaved: {output_file.relative_to(ROOT)}")

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# D2 — Leakage investigation
# --------------------------------------------------

def task_d2(df, X, y):

    numeric_features = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]

    leakage_features = [
        "retention_offer_declined",
        "cancellation_reason"
    ]

    # Prepare the two leakage candidates.
    leak_data = pd.DataFrame(index=df.index)

    leak_data["retention_offer_declined"] = (
        pd.to_numeric(df["retention_offer_declined"], errors="coerce")
    )

    leak_data["cancellation_reason"] = (
        df["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    # D2 leakage scan across all 2,388 rows.
    scan_data = df[numeric_features].copy()
    scan_data[numeric_features] = scan_data[numeric_features].fillna(
        scan_data[numeric_features].median()
    )

    scan_data["retention_offer_declined"] = leak_data[
        "retention_offer_declined"
    ]

    scan_data["cancellation_reason"] = leak_data[
        "cancellation_reason"
    ]

    scan_results = []

    for feature in numeric_features + leakage_features:
        values = scan_data[feature].fillna(
            scan_data[feature].median()
        )

        auc = roc_auc_score(y, values)
        direction_free_auc = max(auc, 1 - auc)

        scan_results.append({
            "feature": feature,
            "single_auc": direction_free_auc,
            "flagged": direction_free_auc >= 0.90
        })

    scan_df = pd.DataFrame(scan_results)
    scan_df.to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False
    )

    print("\nD2 — SINGLE FEATURE LEAKAGE SCAN")
    print(scan_df.to_string(index=False))

    # Compare clean model against model with leakage candidates.
    X_with_leaks = pd.concat(
        [X, leak_data],
        axis=1
    )

    X_train_clean, X_test_clean, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    X_train_leaks, X_test_leaks, _, _ = train_test_split(
        X_with_leaks,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    variants = {
        "clean": (X_train_clean, X_test_clean),
        "with_leaks": (X_train_leaks, X_test_leaks)
    }

    comparison = []

    for variant, (Xtr, Xte) in variants.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=SEED
            ))
        ])

        pipeline.fit(Xtr, y_train)

        probabilities = pipeline.predict_proba(Xte)[:, 1]
        test_auc = roc_auc_score(y_test, probabilities)

        coefficients = np.abs(
            pipeline.named_steps["model"].coef_[0]
        )

        largest_coefficient = float(coefficients.max())

        sorted_coefficients = np.sort(coefficients)[::-1]
        other_coefficients = sorted_coefficients[1:]


        median_other = (
            float(np.median(other_coefficients))
            if len(other_coefficients) else 0.0
        )

        comparison.append({
            "variant": variant,
            "test_auc": test_auc,
            "largest_abs_coefficient": largest_coefficient,
            "median_abs_other_coefficients": median_other
        })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False
    )

    print("\nD2 — MODEL COMPARISON")
    print(comparison_df.to_string(index=False))

    print("\nSaved:")
    print("outputs/leakage_scan.csv")
    print("outputs/leakage_model_comparison.csv")


# --------------------------------------------------
# D3 — Model family comparison using cross-validation
# --------------------------------------------------

def task_d3(X, y):

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    models = {
        "lr": LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ),

        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),

        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7,
            p=1
        ),

        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=SEED
        ),

        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED
        ),

        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=SEED
        ),

        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=SEED
        ),

        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=SEED
        ),

        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=SEED
        ),

        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED
        ),

        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=SEED
        ),

        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=SEED
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy"
    }

    results = []

    print("\nD3 — FIVE-FOLD CROSS-VALIDATION")
    print("Training rows:", len(X_train))
    print("Models:", len(models))

    for name, model in models.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )

        f1_mean = scores["test_f1"].mean()
        f1_std = scores["test_f1"].std(ddof=1)

        auc_mean = scores["test_roc_auc"].mean()
        auc_std = scores["test_roc_auc"].std(ddof=1)

        accuracy_mean = scores["test_accuracy"].mean()
        train_accuracy_mean = scores["train_accuracy"].mean()

        results.append({
            "model": name,
            "cv_f1_mean": f1_mean,
            "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": accuracy_mean,
            "train_accuracy_mean": train_accuracy_mean,
            "fit_seconds_mean": scores["fit_time"].mean()
        })

        print(
            f"{name:20s} "
            f"F1={f1_mean:.4f} "
            f"AUC={auc_mean:.4f} "
            f"Accuracy={accuracy_mean:.4f}"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nSaved: outputs/model_comparison.csv")
    print("\nTop models by cross-validation F1:")
    print(
        result_df.sort_values(
            "cv_f1_mean",
            ascending=False
        ).head(5).to_string(index=False)
    )


# --------------------------------------------------
# D4 — Class imbalance comparison
# --------------------------------------------------

def task_d4(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    # Fit imputer and scaler on training data only.
    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    # SMOTE is applied only to scaled training data.
    X_smote, y_smote = SMOTE(
        random_state=SEED
    ).fit_resample(X_train_scaled, y_train)

    strategies = {
        "none": (
            X_train_scaled,
            y_train,
            LogisticRegression(
                max_iter=1000,
                random_state=SEED
            )
        ),

        "class_weight_balanced": (
            X_train_scaled,
            y_train,
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
                class_weight="balanced"
            )
        ),

        "smote": (
            X_smote,
            y_smote,
            LogisticRegression(
                max_iter=1000,
                random_state=SEED
            )
        )
    }

    results = []

    print("\nD4 — CLASS IMBALANCE COMPARISON")

    for name, (Xtr, ytr, model) in strategies.items():

        model.fit(Xtr, ytr)

        predictions = model.predict(X_test_scaled)
        probabilities = model.predict_proba(X_test_scaled)[:, 1]

        result = {
            "strategy": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }

        results.append(result)

        print(
            f"{name:24s} "
            f"Accuracy={result['accuracy']:.4f} "
            f"Precision={result['precision']:.4f} "
            f"Recall={result['recall']:.4f} "
            f"F1={result['f1']:.4f} "
            f"AUC={result['roc_auc']:.4f}"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False
    )

    # Record the actual SMOTE training counts in D1 JSON.
    baseline_path = OUTPUT_DIR / "split_and_baseline.json"

    with baseline_path.open() as f:
        baseline = json.load(f)

    baseline["train_rows_after_smote"] = int(len(y_smote))
    baseline["train_churners_after_smote"] = int(y_smote.sum())

    baseline_path.write_text(json.dumps(baseline, indent=4))

    print("\nSMOTE training rows:", len(y_smote))
    print("SMOTE training churners:", int(y_smote.sum()))

    print("\nSaved:")
    print("outputs/imbalance_comparison.csv")
    print("Updated outputs/split_and_baseline.json")


# --------------------------------------------------
# D5 — Financial outreach threshold selection
# --------------------------------------------------

def task_d5(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    # Plain logistic regression — no imbalance correction.
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ))
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tp = int(((predictions == 1) & (y_test == 1)).sum())
        fp = int(((predictions == 1) & (y_test == 0)).sum())
        fn = int(((predictions == 0) & (y_test == 1)).sum())

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Expected retained-customer value less contact costs.
        net_value = (
            tp * 0.35 * 4800
            - (tp + fp) * 500
        )

        results.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "net_value_inr": net_value
        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False
    )

    # Best financial threshold.
    best_money = result_df.loc[
        result_df["net_value_inr"].idxmax()
    ]

    # Best F1 threshold; ascending order means ties select lower threshold.
    best_f1 = result_df.sort_values(
        "threshold",
        ascending=True
    ).sort_values(
        "f1",
        ascending=False,
        kind="stable"
    ).iloc[0]

    chosen = {
        "threshold": float(best_money["threshold"]),
        "net_value_inr": float(best_money["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1["threshold"]),
        "lower_threshold": 0.25,
        "upper_threshold": 0.35
    }

    with (OUTPUT_DIR / "chosen_threshold.json").open("w") as f:
        json.dump(chosen, f, indent=4)

    print("\nD5 — OUTREACH THRESHOLD ECONOMICS")
    print(result_df.to_string(index=False))

    print("\nFINANCIAL OPTIMUM")
    print(json.dumps(chosen, indent=4))

    print("\nSaved:")
    print("outputs/threshold_table.csv")
    print("outputs/chosen_threshold.json")


# --------------------------------------------------
# D6 — Logistic regression coefficients and scoring
# --------------------------------------------------

def task_d6(df, X, y):

    # Load the financially selected threshold.
    with (OUTPUT_DIR / "chosen_threshold.json").open() as f:
        chosen = json.load(f)

    threshold = float(chosen["threshold"])

    # Fixed stratified training/test split.
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    # Plain logistic regression pipeline.
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ))
    ])

    # Fit only on training rows for coefficient reporting.
    pipeline.fit(X_train, y_train)

    model = pipeline.named_steps["model"]

    coefficient_df = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_[0]
    })

    coefficient_df.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False
    )

    # Out-of-fold probabilities for all subscribers.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    oof_probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    # Assign risk bands using the selected financial threshold.
    risk_bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(
            oof_probabilities >= threshold / 2,
            "Medium",
            "Low"
        )
    )

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probabilities, 4),
        "risk_band": risk_bands
    })

    scores_df.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False
    )

    # Actual churn rate within each predicted risk band.
    summary = {
        "out_of_fold_auc": float(
            roc_auc_score(y, oof_probabilities)
        ),
        "threshold": threshold,
        "rows_per_band": {},
        "churn_rate_per_band": {}
    }

    for band in ["High", "Medium", "Low"]:

        mask = risk_bands == band

        summary["rows_per_band"][band] = int(mask.sum())

        summary["churn_rate_per_band"][band] = (
            float(y.iloc[np.where(mask)[0]].mean())
            if mask.sum() > 0 else None
        )

    with (OUTPUT_DIR / "churn_scores_summary.json").open("w") as f:
        json.dump(summary, f, indent=4)

    print("\nD6 — LOGISTIC REGRESSION COEFFICIENTS")
    print(coefficient_df.to_string(index=False))

    print("\nD6 — OUT-OF-FOLD SCORING")
    print("Subscribers scored:", len(scores_df))
    print("Out-of-fold ROC-AUC:", round(summary["out_of_fold_auc"], 4))
    print("Threshold:", threshold)

    print("\nRisk band summary:")
    print(json.dumps(summary, indent=4))

    print("\nSaved:")
    print("outputs/lr_coefficients.csv")
    print("outputs/churn_scores.csv")
    print("outputs/churn_scores_summary.json")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    df, X, y = load_data()

    print("PART D — DATA PREPARATION")
    print("Subscribers:", len(df))
    print("Churners:", int(y.sum()))
    print("Churn rate:", round(float(y.mean()), 4))
    print("Model columns after encoding:", X.shape[1])
    print("Remaining missing values:", int(X.isna().sum().sum()))

    X_train, X_test, y_train, y_test = task_d1(df, X, y)

    task_d2(df, X, y)
    task_d3(X, y)
    task_d4(X, y)
    task_d5(X, y)
    task_d6(df, X, y)


if __name__ == "__main__":
    main()
