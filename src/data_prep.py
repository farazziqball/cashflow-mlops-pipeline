from pathlib import Path
import time
import numpy as np
import pandas as pd


class CashflowDataPreparator:
    """Prepares daily customer cashflow and merges market trend indicators."""

    def __init__(
        self,
        accounts_csv_path: str,
        transactions_csv_path: str,
        output_cashflow_csv_path: str = "data/processed/daily_cashflow_with_market.csv",
    ) -> None:
        self.accounts_csv_path = Path(accounts_csv_path)
        self.transactions_csv_path = Path(transactions_csv_path)
        self.output_cashflow_csv_path = Path(output_cashflow_csv_path)

        self.raw_accounts_df: pd.DataFrame | None = None
        self.raw_transactions_df: pd.DataFrame | None = None
        self.daily_cashflow_df: pd.DataFrame | None = None

    def load_raw_tables(self, max_transaction_rows: int | None = None) -> None:
        """Load required account and transaction columns quickly."""
        self.raw_accounts_df = pd.read_csv(
            self.accounts_csv_path,
            usecols=["account_id", "institution", "account_type", "sim_age_days"],
            low_memory=False,
        )
        self.raw_transactions_df = pd.read_csv(
            self.transactions_csv_path,
            nrows=max_transaction_rows,
            usecols=["txn_id", "sender_id", "receiver_id", "amount", "timestamp", "channel"],
            low_memory=False,
        )

    def calculate_daily_inflow_and_outflow(self) -> pd.DataFrame:
        """Compute daily incoming, outgoing, and net cashflow per account."""
        tx_clean = self.raw_transactions_df.copy()
        tx_clean["txn_date"] = pd.to_datetime(tx_clean["timestamp"], errors="coerce").dt.normalize()
        tx_clean = tx_clean.dropna(subset=["txn_date", "amount"])

        daily_inflows = (
            tx_clean.groupby(["receiver_id", "txn_date"], as_index=False)["amount"]
            .agg(daily_inflow_amount="sum", incoming_txn_count="count")
            .rename(columns={"receiver_id": "account_id"})
        )

        daily_outflows = (
            tx_clean.groupby(["sender_id", "txn_date"], as_index=False)["amount"]
            .agg(daily_outflow_amount="sum", outgoing_txn_count="count")
            .rename(columns={"sender_id": "account_id"})
        )

        merged_flow = pd.merge(
            daily_inflows,
            daily_outflows,
            on=["account_id", "txn_date"],
            how="outer",
        )
        merged_flow["daily_inflow_amount"] = merged_flow["daily_inflow_amount"].fillna(0.0)
        merged_flow["daily_outflow_amount"] = merged_flow["daily_outflow_amount"].fillna(0.0)
        merged_flow["incoming_txn_count"] = merged_flow["incoming_txn_count"].fillna(0).astype("int32")
        merged_flow["outgoing_txn_count"] = merged_flow["outgoing_txn_count"].fillna(0).astype("int32")
        merged_flow["daily_net_cashflow"] = (
            merged_flow["daily_inflow_amount"] - merged_flow["daily_outflow_amount"]
        )
        return merged_flow

    def create_daily_market_trends(self, unique_dates: pd.Series) -> pd.DataFrame:
        """Build daily market trend indicators that impact customer cashflow."""
        sorted_dates = pd.Series(sorted(unique_dates.dropna().unique()), name="txn_date")
        day_index = np.arange(len(sorted_dates), dtype=float)

        return pd.DataFrame({
            "txn_date": sorted_dates,
            "market_interest_rate_pct": np.round(14.0 + 1.2 * np.sin(day_index / 12.0), 3),
            "market_inflation_rate_pct": np.round(8.5 + 0.9 * np.cos(day_index / 15.0) + 0.015 * day_index, 3),
            "market_activity_index": np.round(100.0 + 4.5 * np.sin(day_index / 9.0) + 0.08 * day_index, 3),
        })

    def run_data_preparation(self, max_transaction_rows: int | None = None) -> pd.DataFrame:
        """Execute full data prep pipeline and save clean output CSV."""
        start_clock = time.perf_counter()
        self.load_raw_tables(max_transaction_rows=max_transaction_rows)

        flow_df = self.calculate_daily_inflow_and_outflow()
        flow_df = pd.merge(flow_df, self.raw_accounts_df, on="account_id", how="left")
        flow_df["institution"] = flow_df["institution"].fillna("Unknown")
        flow_df["account_type"] = flow_df["account_type"].fillna("personal")
        flow_df["sim_age_days"] = flow_df["sim_age_days"].fillna(365).astype("float32")

        market_df = self.create_daily_market_trends(flow_df["txn_date"])
        flow_df = pd.merge(flow_df, market_df, on="txn_date", how="left")
        flow_df = flow_df.sort_values(["account_id", "txn_date"]).reset_index(drop=True)

        self.output_cashflow_csv_path.parent.mkdir(parents=True, exist_ok=True)
        flow_df.to_csv(self.output_cashflow_csv_path, index=False)
        self.daily_cashflow_df = flow_df

        elapsed_seconds = time.perf_counter() - start_clock
        self.display_preparation_report(elapsed_seconds)
        return self.daily_cashflow_df

    def display_preparation_report(self, elapsed_seconds: float) -> None:
        """Print a clear and clean summary table in the terminal."""
        df = self.daily_cashflow_df
        report_rows = [
            ["Daily Cashflow Rows", f"{len(df):,}"],
            ["Unique Accounts", f"{df['account_id'].nunique():,}"],
            ["Date Window", f"{df['txn_date'].min().date()} -> {df['txn_date'].max().date()}"],
            ["Mean Daily Net Cashflow", f"{df['daily_net_cashflow'].mean():,.2f}"],
            ["Saved File", str(self.output_cashflow_csv_path)],
            ["Execution Speed", f"{elapsed_seconds:.2f}s"],
        ]
        print("\n" + "=" * 64)
        print("  CASHFLOW DATA PREPARATION SUMMARY")
        print("=" * 64)
        print(pd.DataFrame(report_rows, columns=["Summary Item", "Result"]).to_string(index=False))


if __name__ == "__main__":
    acc_path = "data/raw/accounts.csv" if Path("data/raw/accounts.csv").exists() else "accounts.csv"
    txn_path = "data/raw/transactions.csv" if Path("data/raw/transactions.csv").exists() else "transactions.csv"

    preparator = CashflowDataPreparator(
        accounts_csv_path=acc_path,
        transactions_csv_path=txn_path,
    )
    preparator.run_data_preparation()