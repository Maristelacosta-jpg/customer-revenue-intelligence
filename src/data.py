from pathlib import Path

import numpy as np
import pandas as pd


def generate_telco_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer_id = np.array([f"C{index:05d}" for index in range(1, n_rows + 1)])
    tenure = rng.integers(1, 73, n_rows)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n_rows, p=[0.45, 0.35, 0.20])
    support = rng.choice(["Yes", "No"], n_rows, p=[0.30, 0.70])
    paperless = rng.choice(["Yes", "No"], n_rows, p=[0.60, 0.40])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_rows,
        p=[0.34, 0.20, 0.24, 0.22],
    )
    monthly_charge = np.round(rng.normal(68, 25, n_rows).clip(18, 118), 2)
    monthly_charge += np.where(internet == "Fiber optic", 12, np.where(internet == "DSL", 5, -18))
    monthly_charge = np.round(monthly_charge.clip(18, 130), 2)
    total_charge = np.round(monthly_charge * tenure * rng.uniform(0.88, 1.08, n_rows), 2)

    risk_score = (
        1.20 * np.where(contract == "Month-to-month", 1, 0)
        + 1.00 * np.where(internet == "Fiber optic", 1, 0)
        + 0.80 * np.where(payment == "Electronic check", 1, 0)
        + 0.70 * np.where(support == "No", 1, 0)
        + 0.40 * np.where(paperless == "Yes", 1, 0)
        - 0.25 * np.minimum(tenure / 12, 5)
        + 0.020 * (monthly_charge - 70)
    )
    probability = 1 / (1 + np.exp(-(risk_score - 1.60)))
    churn = rng.binomial(1, probability.clip(0.05, 0.78))

    return pd.DataFrame({
        "customer_id": customer_id,
        "tenure_months": tenure,
        "contract": contract,
        "internet_service": internet,
        "tech_support": support,
        "paperless_billing": paperless,
        "payment_method": payment,
        "monthly_charge": monthly_charge,
        "total_charges": total_charge,
        "churn": churn,
    })


def save_dataset(output: Path, n_rows: int = 5000) -> pd.DataFrame:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_telco_data(n_rows=n_rows)
    frame.to_csv(output, index=False)
    return frame
