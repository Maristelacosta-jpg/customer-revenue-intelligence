import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import generate_telco_data


def test_generated_data_has_expected_columns():
    frame = generate_telco_data(n_rows=100)
    expected = {
        "customer_id",
        "tenure_months",
        "contract",
        "internet_service",
        "tech_support",
        "paperless_billing",
        "payment_method",
        "monthly_charge",
        "total_charges",
        "churn",
    }
    assert set(frame.columns) == expected
    assert len(frame) == 100


def test_generated_data_is_reproducible():
    first = generate_telco_data(n_rows=50)
    second = generate_telco_data(n_rows=50)
    pd.testing.assert_frame_equal(first, second)
