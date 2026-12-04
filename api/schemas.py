from pydantic import BaseModel, Field


class CashflowPredictionInput(BaseModel):
    """Input payload combining past customer behavior and market trend indicators."""

    prev_1d_net_cashflow: float = Field(..., description="Yesterday net cashflow (inflow - outflow)")
    prev_1d_inflow_amount: float = Field(..., description="Yesterday incoming amount")
    prev_1d_outflow_amount: float = Field(..., description="Yesterday outgoing amount")
    rolling_3d_net_cashflow: float = Field(..., description="3-day average net cashflow")
    rolling_3d_outflow_amount: float = Field(..., description="3-day average outflow")
    day_of_week: int = Field(1, ge=0, le=6, description="0=Monday .. 6=Sunday")
    sim_age_days: float = Field(365.0, ge=0.0, description="Account/SIM age in days")

    market_interest_rate_pct: float = Field(14.0, description="Current interest rate (%)")
    market_inflation_rate_pct: float = Field(9.0, description="Current inflation rate (%)")
    market_activity_index: float = Field(100.0, description="Current market activity index")

    market_interest_lag1: float | None = Field(None, description="Lag-1 interest rate (%)")
    market_inflation_lag1: float | None = Field(None, description="Lag-1 inflation rate (%)")
    market_activity_lag1: float | None = Field(None, description="Lag-1 market activity index")


class CashflowPredictionOutput(BaseModel):
    """Response payload returned by the cashflow prediction service."""

    model_used: str
    predicted_next_day_cashflow: float
    inference_latency_ms: float