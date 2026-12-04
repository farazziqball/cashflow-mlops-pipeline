from pathlib import Path
import time
import joblib
import pandas as pd


class CashflowPredictor:
    """Loads the trained cashflow model bundle and runs fast single/batch inference."""

    def __init__(self, saved_model_path: str = "models/best_cashflow_model.joblib") -> None:
        self.saved_model_path = Path(saved_model_path)
        self.model_bundle: dict | None = None
        self.trained_model = None
        self.required_features: list[str] = []
        self.model_name: str = "unknown_model"

    def load_model_bundle(self) -> None:
        """Load model artifact, feature names, and metadata from disk."""
        if self.model_bundle is None:
            self.model_bundle = joblib.load(self.saved_model_path)
            self.trained_model = self.model_bundle["trained_model"]
            self.required_features = list(self.model_bundle["feature_columns"])
            self.model_name = str(self.model_bundle.get("model_name", "cashflow_regressor"))

    def align_input_features(self, raw_records_df: pd.DataFrame) -> pd.DataFrame:
        """Ensure required features exist in exact training order without missing errors."""
        self.load_model_bundle()
        aligned_df = raw_records_df.copy()

        # Safe defaults if lag1 market fields are omitted in quick API calls
        fallback_map = {
            "market_interest_lag1": aligned_df.get("market_interest_rate_pct", 14.0),
            "market_inflation_lag1": aligned_df.get("market_inflation_rate_pct", 9.0),
            "market_activity_lag1": aligned_df.get("market_activity_index", 100.0),
            "sim_age_days": 365.0,
            "day_of_week": 1,
        }

        for col_name in self.required_features:
            if col_name not in aligned_df.columns:
                aligned_df[col_name] = fallback_map.get(col_name, 0.0)
            aligned_df[col_name] = pd.to_numeric(aligned_df[col_name], errors="coerce").fillna(0.0)

        return aligned_df[self.required_features]

    def predict_single_cashflow(self, customer_payload: dict) -> dict:
        """Predict next-day net cashflow for one customer record."""
        start_clock = time.perf_counter()
        input_df = pd.DataFrame([customer_payload])
        feature_matrix = self.align_input_features(input_df)
        predicted_value = float(self.trained_model.predict(feature_matrix)[0])
        latency_ms = round((time.perf_counter() - start_clock) * 1000.0, 2)

        return {
            "model_used": self.model_name,
            "predicted_next_day_cashflow": round(predicted_value, 2),
            "inference_latency_ms": latency_ms,
        }

    def predict_batch_cashflow(self, records_df: pd.DataFrame) -> pd.DataFrame:
        """Predict next-day net cashflow for multiple records quickly."""
        self.load_model_bundle()
        feature_matrix = self.align_input_features(records_df)
        predictions = self.trained_model.predict(feature_matrix)

        result_df = records_df.copy()
        result_df["predicted_next_day_cashflow"] = predictions.round(2)
        return result_df


if __name__ == "__main__":
    sample_customer_record = {
        "prev_1d_net_cashflow": 4500.0,
        "prev_1d_inflow_amount": 12000.0,
        "prev_1d_outflow_amount": 7500.0,
        "rolling_3d_net_cashflow": 3200.0,
        "rolling_3d_outflow_amount": 8100.0,
        "day_of_week": 4,
        "sim_age_days": 950.0,
        "market_interest_rate_pct": 14.5,
        "market_inflation_rate_pct": 9.2,
        "market_activity_index": 103.4,
    }
    predictor = CashflowPredictor()
    output = predictor.predict_single_cashflow(sample_customer_record)
    print("\nSingle Prediction Result:")
    print(pd.DataFrame([output]).to_string(index=False))