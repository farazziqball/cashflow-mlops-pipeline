from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


class CashflowModelEvaluator:
    """Evaluates saved cashflow model overall and across customer account types."""

    def __init__(
        self,
        saved_model_path: str = "models/best_cashflow_model.joblib",
        featured_csv_path: str = "data/processed/model_ready_cashflow.csv",
        test_days_count: int = 12,
    ) -> None:
        self.saved_model_path = Path(saved_model_path)
        self.featured_csv_path = Path(featured_csv_path)
        self.test_days_count = test_days_count

        self.model_bundle: dict | None = None
        self.eval_test_df: pd.DataFrame | None = None

    def load_saved_bundle(self) -> None:
        """Load trained model bundle from disk."""
        self.model_bundle = joblib.load(self.saved_model_path)

    def prepare_evaluation_slice(self) -> pd.DataFrame:
        """Extract the same holdout test window used during evaluation."""
        df = pd.read_csv(self.featured_csv_path, parse_dates=["txn_date"])
        df = df.sort_values(["txn_date", "account_id"]).reset_index(drop=True)
        unique_dates = sorted(df["txn_date"].unique())
        split_index = max(1, len(unique_dates) - self.test_days_count)
        cutoff_date = unique_dates[split_index]
        return df[df["txn_date"] >= cutoff_date].copy()

    def run_evaluation(self) -> dict[str, float]:
        """Compute overall metrics and per-account-type error table."""
        start_clock = time.perf_counter()
        self.load_saved_bundle()

        test_slice = self.prepare_evaluation_slice()
        trained_model = self.model_bundle["trained_model"]
        feature_cols = self.model_bundle["feature_columns"]
        target_col = self.model_bundle["target_column"]

        actual_values = test_slice[target_col]
        predicted_values = trained_model.predict(test_slice[feature_cols])
        test_slice["predicted_next_cashflow"] = predicted_values
        test_slice["absolute_error"] = (actual_values - predicted_values).abs()
        self.eval_test_df = test_slice

        overall_metrics = {
            "mean_absolute_error": float(mean_absolute_error(actual_values, predicted_values)),
            "root_mean_squared_error": float(root_mean_squared_error(actual_values, predicted_values)),
            "r2_score": float(r2_score(actual_values, predicted_values)),
        }

        elapsed_seconds = time.perf_counter() - start_clock
        self.display_evaluation_report(overall_metrics, elapsed_seconds)
        return overall_metrics

    def display_evaluation_report(self, overall_metrics: dict[str, float], elapsed_seconds: float) -> None:
        """Print clean evaluation metrics with full names and segment breakdown."""
        print("\n" + "=" * 78)
        print(f"  MODEL EVALUATION REPORT ({self.model_bundle['model_name']})")
        print("=" * 78)

        summary_table = pd.DataFrame(
            [
                ["Test Rows Evaluated", f"{len(self.eval_test_df):,}"],
                ["Mean Absolute Error (Avg Error)", f"{overall_metrics['mean_absolute_error']:,.2f}"],
                ["Root Mean Squared Error", f"{overall_metrics['root_mean_squared_error']:,.2f}"],
                ["R2 Score (Fit Quality)", f"{overall_metrics['r2_score']:.4f}"],
                ["Execution Speed", f"{elapsed_seconds:.2f}s"],
            ],
            columns=["Evaluation Metric", "Value"],
        )
        print(summary_table.to_string(index=False))

        if "account_type" in self.eval_test_df.columns:
            segment_table = (
                self.eval_test_df.groupby("account_type", as_index=False)["absolute_error"]
                .agg(samples="count", mean_absolute_error="mean")
                .sort_values("mean_absolute_error")
            )
            segment_table["mean_absolute_error"] = segment_table["mean_absolute_error"].round(2)
            print("\nMean Absolute Error Breakdown by Account Type:")
            print(segment_table.to_string(index=False))
        print("=" * 78)


if __name__ == "__main__":
    evaluator = CashflowModelEvaluator()
    evaluator.run_evaluation()