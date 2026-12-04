from fastapi import FastAPI, HTTPException
from api.schemas import CashflowPredictionInput, CashflowPredictionOutput
from src.predict import CashflowPredictor


app = FastAPI(
    title="AI Cashflow Prediction MLOps API",
    description="Predicts next-day customer net cashflow using behavioral history and market trends.",
    version="1.0.0",
)

cashflow_predictor = CashflowPredictor(saved_model_path="models/best_cashflow_model.joblib")


@app.get("/health")
def health_check() -> dict:
    """Verify service readiness and model availability."""
    model_exists = cashflow_predictor.saved_model_path.exists()
    return {
        "status": "healthy" if model_exists else "model_missing",
        "model_path": str(cashflow_predictor.saved_model_path),
    }


@app.post("/predict", response_model=CashflowPredictionOutput)
def predict_cashflow(payload: CashflowPredictionInput) -> CashflowPredictionOutput:
    """Return predicted next-day net cashflow for a customer."""
    try:
        result = cashflow_predictor.predict_single_cashflow(payload.model_dump())
        return CashflowPredictionOutput(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Trained model file not found. Run train.py first.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc