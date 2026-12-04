from pathlib import Path
import pandas as pd
import pytest


def test_prepared_and_featured_datasets_exist_and_valid() -> None:
    """Verify processed data files when present locally; skip cleanly in CI without raw data."""
    cashflow_file = Path("data/processed/daily_cashflow_with_market.csv")
    featured_file = Path("data/processed/model_ready_cashflow.csv")

    if not cashflow_file.exists() or not featured_file.exists():
        pytest.skip("Processed CSV datasets are not tracked in Git; skipping local dataset check in CI.")

    cashflow_df = pd.read_csv(cashflow_file)
    featured_df = pd.read_csv(featured_file)

    assert len(cashflow_df) > 0, "daily_cashflow_with_market.csv is empty"
    assert len(featured_df) > 0, "model_ready_cashflow.csv is empty"

    expected_cols = {
        "account_id",
        "txn_date",
        "daily_net_cashflow",
        "market_interest_rate_pct",
        "market_inflation_rate_pct",
        "target_next_day_cashflow",
    }
    assert expected_cols.issubset(set(featured_df.columns)), "Missing expected cashflow/market columns"
    assert featured_df["target_next_day_cashflow"].isna().sum() == 0, "Target has unexpected NaN values"