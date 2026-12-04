import argparse
from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.train import CashflowModelTrainer


class CashflowHealthMonitor:
    """Monitors feature drift, mean absolute error, and triggers automated retraining."""

    MONITORED_NUMERIC_COLUMNS = [
        "prev_1d_net_cashflow",
        "prev_1d_outflow_amount",
        "rolling_3d_net_cashflow",
        "market_interest_rate_pct",
        "market_inflation_rate_pct",
        "market_activity_index",
    ]

    def __init__(
        self,
        featured_csv_path: str = "data/processed/model_ready_cashflow.csv",
        saved_model_path: str = "models/best_cashflow_model.joblib",
        drift_z_threshold: float = 0.50,
        max_allowed_mean_absolute_error: float | None = None,
        auto_retrain: bool = False,
    ) -> None:
        self.featured_csv_path = Path(featured_csv_path)
        self.saved_model_path = Path(saved_model_path)
        self.drift_z_threshold = drift_z_threshold
        self.max_allowed_mean_absolute_error = max_allowed_mean_absolute_error
        self.auto_retrain = auto_retrain

        self.drift_report_df: pd.DataFrame | None = None
        self.observed_mean_absolute_error: float | None = None
        self.retrain_decision: str = "HEALTHY"
        self.retrain_executed: bool = False

    def compute_feature_drift_table(
        self,
        reference_df: pd.DataFrame,
        recent_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compare recent window means against reference window using standardized shift."""
        drift_rows = []
        for col_name in self.MONITORED_NUMERIC_COLUMNS:
            if col_name not in reference_df.columns or col_name not in recent_df.columns:
                continue

            ref_series = pd.to_numeric(reference_df[col_name], errors="coerce").dropna()
            rec_series = pd.to_numeric(recent_df[col_name], errors="coerce").dropna()
            if ref_series.empty or rec_series.empty:
                continue

            ref_mean = float(ref_series.mean())
            rec_mean = float(rec_series.mean())
            ref_std = float(ref_series.std())

            denom = ref_std if ref_std > 1e-6 else 1.0
            standardized_shift = abs(rec_mean - ref_mean) / denom
            drift_flag = "DRIFT_ALERT" if standardized_shift >= self.drift_z_threshold else "OK"

            drift_rows.append({
                "Feature": col_name,
                "Reference Mean": round(ref_mean, 2),
                "Recent Mean": round(rec_mean, 2),
                "Shift (Std Units)": round(standardized_shift, 3),
                "Status": drift_flag,
            })

        return pd.DataFrame(drift_rows)

    def evaluate_retrain_trigger(self, recent_df: pd.DataFrame) -> str:
        """Check whether error or drift suggests model retraining."""
        model_bundle = joblib.load(self.saved_model_path)
        trained_model = model_bundle["trained_model"]
        feature_cols = model_bundle["feature_columns"]
        target_col = model_bundle["target_column"]

        if target_col in recent_df.columns and all(c in recent_df.columns for c in feature_cols):
            preds = trained_model.predict(recent_df[feature_cols])
            self.observed_mean_absolute_error = float(mean_absolute_error(recent_df[target_col], preds))

        any_feature_drifted = (
            self.drift_report_df is not None
            and not self.drift_report_df.empty
            and (self.drift_report_df["Status"] == "DRIFT_ALERT").any()
        )

        error_breached = (
            self.max_allowed_mean_absolute_error is not None
            and self.observed_mean_absolute_error is not None
            and self.observed_mean_absolute_error > self.max_allowed_mean_absolute_error
        )

        if error_breached or any_feature_drifted:
            self.retrain_decision = "RETRAIN_RECOMMENDED"
        else:
            self.retrain_decision = "HEALTHY_NO_RETRAIN_NEEDED"

        return self.retrain_decision

    def trigger_automated_retraining(self) -> None:
        """Run trainer automatically when drift or error threshold triggers retraining."""
        trainer = CashflowModelTrainer(
            featured_csv_path=str(self.featured_csv_path),
            saved_model_path=str(self.saved_model_path),
        )
        trainer.run_training_comparison(trigger_reason="monitor_drift_or_error_alert")
        self.retrain_executed = True

    def run_health_check(self, recent_days: int = 10) -> str:
        """Run drift and model health check on the latest window; retrain if enabled."""
        start_clock = time.perf_counter()
        full_df = pd.read_csv(self.featured_csv_path, parse_dates=["txn_date"])
        full_df = full_df.sort_values(["txn_date", "account_id"]).reset_index(drop=True)

        unique_dates = sorted(full_df["txn_date"].unique())
        split_idx = max(1, len(unique_dates) - recent_days)
        cutoff_date = unique_dates[split_idx]

        reference_slice = full_df[full_df["txn_date"] < cutoff_date]
        recent_slice = full_df[full_df["txn_date"] >= cutoff_date]

        self.drift_report_df = self.compute_feature_drift_table(reference_slice, recent_slice)
        decision = self.evaluate_retrain_trigger(recent_slice)

        if decision == "RETRAIN_RECOMMENDED" and self.auto_retrain:
            self.trigger_automated_retraining()

        elapsed_seconds = time.perf_counter() - start_clock
        self.display_monitoring_report(elapsed_seconds)
        return decision

    def display_monitoring_report(self, elapsed_seconds: float) -> None:
        """Print clean drift table, health decision, and auto-retrain status."""
        print("\n" + "=" * 78)
        print("  CASHFLOW MODEL & FEATURE DRIFT MONITORING REPORT")
        print("=" * 78)
        if self.drift_report_df is not None and not self.drift_report_df.empty:
            print(self.drift_report_df.to_string(index=False))
        print("-" * 78)
        mae_text = (
            f"{self.observed_mean_absolute_error:,.2f}"
            if self.observed_mean_absolute_error is not None
            else "N/A"
        )
        print(f"  Recent Mean Absolute Error : {mae_text}")
        print(f"  Health Decision            : {self.retrain_decision}")
        print(f"  Auto-Retrain Executed      : {'YES' if self.retrain_executed else 'NO'}")
        print(f"  Execution Speed            : {elapsed_seconds:.2f}s")
        print("=" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor cashflow model drift and optionally retrain.")
    parser.add_argument("--auto-retrain", action="store_true", help="Trigger retraining on drift/error alert.")
    parser.add_argument("--recent-days", type=int, default=10, help="Recent window size in days.")
    parser.add_argument("--drift-threshold", type=float, default=0.50, help="Standardized shift threshold.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    monitor = CashflowHealthMonitor(
        drift_z_threshold=args.drift_threshold,
        auto_retrain=args.auto_retrain,
    )
    monitor.run_health_check(recent_days=args.recent_days)