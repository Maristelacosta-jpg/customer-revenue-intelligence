from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import save_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "customers.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METRICS_PATH = PROJECT_ROOT / "data" / "model_metrics.csv"


def build_pipeline(model):
    numeric = ["tenure_months", "monthly_charge", "total_charges"]
    categorical = [
        "contract",
        "internet_service",
        "tech_support",
        "paperless_billing",
        "payment_method",
    ]
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])


def train():
    frame = save_dataset(DATA_PATH)
    features = frame.drop(columns=["customer_id", "churn"])
    target = frame["churn"]

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    metrics = []
    predictions = {}
    trained = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        pipeline.fit(train_x, train_y)
        probability = pipeline.predict_proba(test_x)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        predictions[name] = probability
        trained[name] = pipeline
        metrics.append({
            "model": name,
            "accuracy": accuracy_score(test_y, prediction),
            "precision": precision_score(test_y, prediction, zero_division=0),
            "recall": recall_score(test_y, prediction, zero_division=0),
            "f1": f1_score(test_y, prediction, zero_division=0),
            "roc_auc": roc_auc_score(test_y, probability),
            "average_precision": average_precision_score(test_y, probability),
        })

    metrics_frame = pd.DataFrame(metrics)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_frame.to_csv(METRICS_PATH, index=False)

    best_name = metrics_frame.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    best_model = trained[best_name]
    best_model.fit(features, target)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    scored = features.copy()
    scored["customer_id"] = frame["customer_id"].values
    scored["churn_probability"] = best_model.predict_proba(features)[:, 1]
    scored["actual_churn"] = target.values
    scored.to_csv(PROJECT_ROOT / "data" / "scored_customers.csv", index=False)
    print(f"Best model: {best_name}")
    print(metrics_frame.to_string(index=False))
    print(f"Confusion matrix:\n{confusion_matrix(test_y, (predictions[best_name] >= 0.5).astype(int))}")


if __name__ == "__main__":
    train()
