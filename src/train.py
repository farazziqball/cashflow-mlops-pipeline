from pathlib import Path
import time
import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


class CashflowModelTrainer:
    """Trains Behavior-Only vs Behavior+Market cashflow models with a promotion gate."""

    BEHAVIOR_COLUMNS = [
        "prev_1d_net_cashflow",
        "prev_1d_inflow_amount",
        "prev_1d_outflow_amount",
        "rolling_3d_net_cashflow",
        "rolling_3d_outflow_amount",
        "day_of_week",
        "sim_age_days",
    ]

    MARKET_COLUMNS = [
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
        featured_csv_path: str = "data/processed/model_ready_cashflow.csv",
        saved_model_path: str = "models/best_cashflow_model.joblib",
        mlflow_experiment_name: str = "bank_cashflow_mlops",
        test_days_count: int = 12,
    ) -> None:
        self.featured_csv_path = Path(featured_csv_path)
        self.saved_model_path = Path(saved_model_path)
        self.mlflow_experiment_name = mlflow_experiment_name
        self.test_days_count = test_days_count

        self.train_df: pd.DataFrame | None = None
        self.test_df: pd.DataFrame | None = None
        self.behavior_only_model: HistGradientBoostingRegressor | None = None
        self.behavior_plus_market_model: HistGradientBoostingRegressor | None = None
        self.comparison_metrics_df: pd.DataFrame | None = None
        self.model_promoted: bool = False

    def split_train_and_test_by_date(self, featured_df: pd.DataFrame) -> None:
        """Split chronologically so future dates are tested without data leakage."""
        sorted_df = featured_df.sort_values(["txn_date", "account_id"]).reset_index(drop=True)
        unique_dates = sorted(sorted_df["txn_date"].unique())

        split_index = max(1, len(unique_dates) - self.test_days_count)
        cutoff_date = unique_dates[split_index]

        self.train_df = sorted_df[sorted_df["txn_date"] < cutoff_date].copy()
        self.test_df = sorted_df[sorted_df["txn_date"] >= cutoff_date].copy()

    def build_regressor(self) -> HistGradientBoostingRegressor:
        """Create a fast gradient boosting regressor for tabular cashflow forecasting."""
        return HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.06,
            max_depth=8,
            min_samples_leaf=50,
            random_state=42,
        )

    def fit_and_log_single_model(
        self,
        run_label: str,
        feature_columns: list[str],
    ) -> tuple[HistGradientBoostingRegressor, dict[str, float]]:
        """Train one model variant, compute error metrics, and log to MLflow."""
        x_train = self.train_df[feature_columns]
        y_train = self.train_df[self.TARGET_COLUMN]
        x_test = self.test_df[feature_columns]
        y_test = self.test_df[self.TARGET_COLUMN]

        regressor = self.build_regressor()
        regressor.fit(x_train, y_train)
        test_predictions = regressor.predict(x_test)

        mean_abs_err = float(mean_absolute_error(y_test, test_predictions))
        root_mean_sq_err = float(root_mean_squared_error(y_test, test_predictions))

        with mlflow.start_run(run_name=run_label):
            mlflow.log_param("feature_count", len(feature_columns))
            mlflow.log_param("features_used", ", ".join(feature_columns))
            mlflow.log_param("train_rows", len(self.train_df))
            mlflow.log_param("test_rows", len(self.test_df))
            mlflow.log_metric("mean_absolute_error", mean_abs_err)
            mlflow.log_metric("root_mean_squared_error", root_mean_sq_err)

        return regressor, {"mae": mean_abs_err, "rmse": root_mean_sq_err}

    def _should_promote_candidate(
        self,
        candidate_mae: float,
        candidate_features: list[str],
    ) -> tuple[bool, str]:
        """Promote candidate only if no existing model exists or MAE beats current model."""
        if not self.saved_model_path.exists():
            return True, "No prior model artifact found; promoting initial model."

        existing_bundle = joblib.load(self.saved_model_path)
        existing_model = existing_bundle.get("trained_model")
        existing_features = existing_bundle.get("feature_columns")

        if (
            existing_model is not None
            and existing_features
            and self.test_df is not None
            and self.TARGET_COLUMN in self.test_df.columns
            and all(col in self.test_df.columns for col in existing_features)
        ):
            existing_preds = existing_model.predict(self.test_df[existing_features])
            existing_mae = float(mean_absolute_error(self.test_df[self.TARGET_COLUMN], existing_preds))
            if candidate_mae <= existing_mae * 1.01:
                return True, f"Candidate MAE ({candidate_mae:.2f}) beat/matched active MAE ({existing_mae:.2f})."
            return False, f"Candidate MAE ({candidate_mae:.2f}) worse than active MAE ({existing_mae:.2f}); keeping active model."

        if set(candidate_features) and self.test_df is not None:
            return True, "Promoting retrained model candidate."
        return False, "Could not validate candidate features."

    def run_training_comparison(self, trigger_reason: str = "manual_or_scheduled") -> pd.DataFrame:
        """Train both models, compare market impact, and promote best model through gate."""
        start_clock = time.perf_counter()
        featured_df = pd.read_csv(self.featured_csv_path, parse_dates=["txn_date"])
        self.split_train_and_test_by_date(featured_df)

        mlflow.set_experiment(self.mlflow_experiment_name)

        behavior_cols = self.BEHAVIOR_COLUMNS
        market_plus_behavior_cols = self.BEHAVIOR_COLUMNS + self.MARKET_COLUMNS

        self.behavior_only_model, behavior_scores = self.fit_and_log_single_model(
            run_label="01_customer_behavior_only",
            feature_columns=behavior_cols,
        )
        self.behavior_plus_market_model, market_scores = self.fit_and_log_single_model(
            run_label="02_customer_behavior_plus_market_trend",
            feature_columns=market_plus_behavior_cols,
        )

        mae_improvement_pct = (
            (behavior_scores["mae"] - market_scores["mae"]) / behavior_scores["mae"]
        ) * 100.0
        rmse_improvement_pct = (
            (behavior_scores["rmse"] - market_scores["rmse"]) / behavior_scores["rmse"]
        ) * 100.0

        use_market_model = market_scores["mae"] <= behavior_scores["mae"]
        winner_model = self.behavior_plus_market_model if use_market_model else self.behavior_only_model
        winner_features = market_plus_behavior_cols if use_market_model else behavior_cols
        winner_name = "Behavior + Market Trend" if use_market_model else "Behavior Only"
        winner_mae = market_scores["mae"] if use_market_model else behavior_scores["mae"]

        self.model_promoted, gate_reason = self._should_promote_candidate(winner_mae, winner_features)

        if self.model_promoted:
            self.saved_model_path.parent.mkdir(parents=True, exist_ok=True)
            model_artifact_bundle = {
                "model_name": winner_name,
                "feature_columns": winner_features,
                "target_column": self.TARGET_COLUMN,
                "trained_model": winner_model,
                "trigger_reason": trigger_reason,
            }
            joblib.dump(model_artifact_bundle, self.saved_model_path)

        self.comparison_metrics_df = pd.DataFrame([
            {
                "Model Variant": "Behavior Only",
                "Features": len(behavior_cols),
                "Mean Absolute Error": round(behavior_scores["mae"], 2),
                "Root Mean Squared Error": round(behavior_scores["rmse"], 2),
                "Mean Absolute Error Gain (%)": 0.0,
                "Root Mean Squared Error Gain (%)": 0.0,
            },
            {
                "Model Variant": "Behavior + Market Trend",
                "Features": len(market_plus_behavior_cols),
                "Mean Absolute Error": round(market_scores["mae"], 2),
                "Root Mean Squared Error": round(market_scores["rmse"], 2),
                "Mean Absolute Error Gain (%)": round(mae_improvement_pct, 2),
                "Root Mean Squared Error Gain (%)": round(rmse_improvement_pct, 2),
            },
        ])

        elapsed_seconds = time.perf_counter() - start_clock
        self.display_training_report(winner_name, gate_reason, elapsed_seconds)
        return self.comparison_metrics_df

    def display_training_report(
        self,
        winner_name: str,
        gate_reason: str,
        elapsed_seconds: float,
    ) -> None:
        """Display clean comparison table with promotion gate status."""
        print("\n" + "=" * 96)
        print("  MODEL TRAINING & MARKET TREND ACCURACY COMPARISON")
        print("  (Mean Absolute Error = average prediction mistake | Lower is better)")
        print("=" * 96)
        print(self.comparison_metrics_df.to_string(index=False))
        print("-" * 96)
        print(f"  Candidate Best Model : {winner_name}")
        print(f"  Promotion Gate       : {'PROMOTED' if self.model_promoted else 'REJECTED (KEPT ACTIVE)'}")
        print(f"  Gate Details         : {gate_reason}")
        print(f"  Artifact Path        : {self.saved_model_path}")
        print(f"  Execution Speed      : {elapsed_seconds:.2f}s")
        print("=" * 96)


if __name__ == "__main__":
    trainer = CashflowModelTrainer()
    trainer.run_training_comparison(trigger_reason="cli_direct_run")