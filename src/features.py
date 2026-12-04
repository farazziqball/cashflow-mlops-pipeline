from pathlib import Path
import time
import pandas as pd


class CashflowFeatureBuilder:
    """Builds historical behavior features, market lag features, and forecast target."""

    BEHAVIOR_FEATURE_COLUMNS = [
        "prev_1d_net_cashflow",
        "prev_1d_inflow_amount",
        "prev_1d_outflow_amount",
        "rolling_3d_net_cashflow",
        "rolling_3d_outflow_amount",
        "day_of_week",
        "sim_age_days",
    ]

    MARKET_FEATURE_COLUMNS = [
        "market_interest_rate_pct",
        "market_inflation_rate_pct",
        "market_activity_index",
        "market_interest_lag1",
        "market_inflation_lag1",
        "market_activity_lag1",
    ]

    TARGET_COLUMN = "target_next_day_cashflow"

    def __init__(
        self,
        input_cashflow_csv_path: str = "data/processed/daily_cashflow_with_market.csv",
        output_features_csv_path: str = "data/processed/model_ready_cashflow.csv",
    ) -> None:
        self.input_cashflow_csv_path = Path(input_cashflow_csv_path)
        self.output_features_csv_path = Path(output_features_csv_path)
        self.featured_cashflow_df: pd.DataFrame | None = None

    def add_customer_behavior_features(self, cashflow_df: pd.DataFrame) -> pd.DataFrame:
        """Create past transaction lags and rolling cashflow averages per account."""
        df = cashflow_df.sort_values(["account_id", "txn_date"]).reset_index(drop=True)
        net_group = df.groupby("account_id")["daily_net_cashflow"]
        inflow_group = df.groupby("account_id")["daily_inflow_amount"]
        outflow_group = df.groupby("account_id")["daily_outflow_amount"]

        df["prev_1d_net_cashflow"] = net_group.shift(1)
        df["prev_1d_inflow_amount"] = inflow_group.shift(1)
        df["prev_1d_outflow_amount"] = outflow_group.shift(1)
        df["rolling_3d_net_cashflow"] = net_group.transform(
            lambda series: series.shift(1).rolling(3, min_periods=1).mean()
        )
        df["rolling_3d_outflow_amount"] = outflow_group.transform(
            lambda series: series.shift(1).rolling(3, min_periods=1).mean()
        )
        df["day_of_week"] = df["txn_date"].dt.dayofweek.astype("int8")
        return df

    def add_market_lag_features(self, cashflow_df: pd.DataFrame) -> pd.DataFrame:
        """Create 1-day lagged market indicators without future data leakage."""
        df = cashflow_df.copy()
        acc_group = df.groupby("account_id")

        df["market_interest_lag1"] = acc_group["market_interest_rate_pct"].shift(1).fillna(
            df["market_interest_rate_pct"]
        )
        df["market_inflation_lag1"] = acc_group["market_inflation_rate_pct"].shift(1).fillna(
            df["market_inflation_rate_pct"]
        )
        df["market_activity_lag1"] = acc_group["market_activity_index"].shift(1).fillna(
            df["market_activity_index"]
        )
        return df

    def run_feature_engineering(self) -> pd.DataFrame:
        """Build all features and target column, then save model-ready dataset."""
        start_clock = time.perf_counter()

        base_df = pd.read_csv(self.input_cashflow_csv_path, parse_dates=["txn_date"])
        featured_df = self.add_customer_behavior_features(base_df)
        featured_df = self.add_market_lag_features(featured_df)

        featured_df[self.TARGET_COLUMN] = featured_df.groupby("account_id")["daily_net_cashflow"].shift(-1)
        clean_df = featured_df.dropna(
            subset=["prev_1d_net_cashflow", self.TARGET_COLUMN]
        ).reset_index(drop=True)

        self.output_features_csv_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(self.output_features_csv_path, index=False)
        self.featured_cashflow_df = clean_df

        elapsed_seconds = time.perf_counter() - start_clock
        self.display_feature_report(elapsed_seconds)
        return self.featured_cashflow_df

    def display_feature_report(self, elapsed_seconds: float) -> None:
        """Print clean summary table of built features."""
        df = self.featured_cashflow_df
        report_rows = [
            ["Model-Ready Rows", f"{len(df):,}"],
            ["Behavior Feature Count", str(len(self.BEHAVIOR_FEATURE_COLUMNS))],
            ["Market Feature Count", str(len(self.MARKET_FEATURE_COLUMNS))],
            ["Target Column", self.TARGET_COLUMN],
            ["Output File", str(self.output_features_csv_path)],
            ["Execution Speed", f"{elapsed_seconds:.2f}s"],
        ]
        print("\n" + "=" * 64)
        print("  CASHFLOW FEATURE ENGINEERING SUMMARY")
        print("=" * 64)
        print(pd.DataFrame(report_rows, columns=["Feature Metric", "Details"]).to_string(index=False))


if __name__ == "__main__":
    feature_builder = CashflowFeatureBuilder()
    feature_builder.run_feature_engineering()