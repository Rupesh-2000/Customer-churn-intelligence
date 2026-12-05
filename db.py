"""SQLite database connection, schema initialization, ingestion, and analytical SQL queries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError

import config


class DatabaseError(Exception):
    """Raised when a database operation fails."""


def get_engine(db_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine with SQLite foreign key enforcement enabled."""
    url = db_url or config.DATABASE_URL
    engine = create_engine(url, future=True)

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

    return engine


def init_db(engine: Engine | None = None, schema_path: Path | None = None) -> Engine:
    """Initialize relational SQLite tables from schema.sql."""
    eng = engine or get_engine()
    schema_file = Path(schema_path) if schema_path else config.SCHEMA_PATH
    if not schema_file.exists():
        raise DatabaseError(f"Schema file not found at '{schema_file}'.")

    sql_script = schema_file.read_text(encoding="utf-8")
    try:
        raw_conn = eng.raw_connection()
        try:
            raw_conn.executescript(sql_script)
            raw_conn.commit()
        finally:
            raw_conn.close()
        return eng
    except Exception as exc:
        raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc


def ingest_customer_data(df: pd.DataFrame, engine: Engine | None = None) -> int:
    """Populate normalized customers, customer_services, and customer_billing tables."""
    eng = init_db(engine)
    if df.empty:
        return 0

    work_df = df.copy()
    if config.ID_COLUMN not in work_df.columns:
        raise DatabaseError(f"Cannot ingest data without '{config.ID_COLUMN}' column.")

    # Normalize Churn column to integer or None
    if config.TARGET_COLUMN in work_df.columns:
        churn_series = work_df[config.TARGET_COLUMN]
        if not pd.api.types.is_numeric_dtype(churn_series):
            churn_series = (
                churn_series.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
            )
        work_df["churn_actual"] = pd.to_numeric(churn_series, errors="coerce")
    else:
        work_df["churn_actual"] = None

    customers_rows = []
    services_rows = []
    billing_rows = []

    for row in work_df.to_dict(orient="records"):
        cid = str(row[config.ID_COLUMN])
        customers_rows.append(
            {
                "customer_id": cid,
                "gender": row.get("gender"),
                "senior_citizen": int(row["SeniorCitizen"]) if pd.notna(row.get("SeniorCitizen")) else None,
                "partner": row.get("Partner"),
                "dependents": row.get("Dependents"),
                "tenure": int(row["tenure"]) if pd.notna(row.get("tenure")) else None,
            }
        )
        services_rows.append(
            {
                "customer_id": cid,
                "phone_service": row.get("PhoneService"),
                "multiple_lines": row.get("MultipleLines"),
                "internet_service": row.get("InternetService"),
                "online_security": row.get("OnlineSecurity"),
                "online_backup": row.get("OnlineBackup"),
                "device_protection": row.get("DeviceProtection"),
                "tech_support": row.get("TechSupport"),
                "streaming_tv": row.get("StreamingTV"),
                "streaming_movies": row.get("StreamingMovies"),
            }
        )
        billing_rows.append(
            {
                "customer_id": cid,
                "contract": row.get("Contract"),
                "paperless_billing": row.get("PaperlessBilling"),
                "payment_method": row.get("PaymentMethod"),
                "monthly_charges": float(row["MonthlyCharges"]) if pd.notna(row.get("MonthlyCharges")) else None,
                "total_charges": float(row["TotalCharges"]) if pd.notna(row.get("TotalCharges")) else None,
                "churn_actual": int(row["churn_actual"]) if pd.notna(row.get("churn_actual")) else None,
            }
        )

    try:
        with eng.begin() as conn:
            conn.execute(text("DELETE FROM churn_predictions"))
            conn.execute(text("DELETE FROM customer_billing"))
            conn.execute(text("DELETE FROM customer_services"))
            conn.execute(text("DELETE FROM customers"))

            conn.execute(
                text(
                    """
                    INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents, tenure)
                    VALUES (:customer_id, :gender, :senior_citizen, :partner, :dependents, :tenure)
                    """
                ),
                customers_rows,
            )
            conn.execute(
                text(
                    """
                    INSERT INTO customer_services (
                        customer_id, phone_service, multiple_lines, internet_service,
                        online_security, online_backup, device_protection, tech_support,
                        streaming_tv, streaming_movies
                    ) VALUES (
                        :customer_id, :phone_service, :multiple_lines, :internet_service,
                        :online_security, :online_backup, :device_protection, :tech_support,
                        :streaming_tv, :streaming_movies
                    )
                    """
                ),
                services_rows,
            )
            conn.execute(
                text(
                    """
                    INSERT INTO customer_billing (
                        customer_id, contract, paperless_billing, payment_method,
                        monthly_charges, total_charges, churn_actual
                    ) VALUES (
                        :customer_id, :contract, :paperless_billing, :payment_method,
                        :monthly_charges, :total_charges, :churn_actual
                    )
                    """
                ),
                billing_rows,
            )
        return len(customers_rows)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to ingest customer records: {exc}") from exc


def save_predictions(
    predictions_df: pd.DataFrame,
    model_name: str,
    engine: Engine | None = None,
    replace_existing: bool = True,
) -> int:
    """Persist churn predictions for customers already stored in the database."""
    eng = init_db(engine)
    if predictions_df.empty:
        return 0

    required = {config.ID_COLUMN, "churn_probability", "predicted_churn", "risk_category", "estimated_revenue_at_risk"}
    missing = required - set(predictions_df.columns)
    if missing:
        raise DatabaseError(f"Predictions DataFrame missing columns: {sorted(missing)}")

    rows = [
        {
            "customer_id": str(r[config.ID_COLUMN]),
            "churn_probability": float(r["churn_probability"]),
            "predicted_churn": int(r["predicted_churn"]),
            "risk_category": str(r["risk_category"]),
            "estimated_revenue_at_risk": float(r["estimated_revenue_at_risk"]),
            "model_name": model_name,
        }
        for r in predictions_df.to_dict(orient="records")
    ]

    try:
        with eng.begin() as conn:
            if replace_existing:
                conn.execute(text("DELETE FROM churn_predictions"))
            conn.execute(
                text(
                    """
                    INSERT INTO churn_predictions (
                        customer_id, churn_probability, predicted_churn,
                        risk_category, estimated_revenue_at_risk, model_name
                    ) VALUES (
                        :customer_id, :churn_probability, :predicted_churn,
                        :risk_category, :estimated_revenue_at_risk, :model_name
                    )
                    """
                ),
                rows,
            )
        return len(rows)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to save churn predictions: {exc}") from exc


def get_executive_kpis(engine: Engine | None = None) -> dict[str, Any]:
    """Run SQL KPI aggregation across customers, billing, and predictions tables."""
    eng = engine or get_engine()
    query = text(
        """
        SELECT
            COUNT(c.customer_id) AS total_customers,
            COALESCE(SUM(CASE WHEN b.churn_actual = 1 THEN 1 ELSE 0 END), 0) AS churned_customers,
            COALESCE(AVG(CAST(b.churn_actual AS REAL)), 0.0) AS churn_rate,
            COALESCE(AVG(b.monthly_charges), 0.0) AS avg_monthly_charges,
            COALESCE(SUM(CASE WHEN p.risk_category = 'High Risk' THEN 1 ELSE 0 END), 0) AS high_risk_customers,
            COALESCE(SUM(p.estimated_revenue_at_risk), 0.0) AS estimated_revenue_at_risk
        FROM customers c
        LEFT JOIN customer_billing b ON c.customer_id = b.customer_id
        LEFT JOIN (
            SELECT p1.*
            FROM churn_predictions p1
            INNER JOIN (
                SELECT customer_id, MAX(prediction_id) AS max_id
                FROM churn_predictions
                GROUP BY customer_id
            ) latest ON p1.customer_id = latest.customer_id AND p1.prediction_id = latest.max_id
        ) p ON c.customer_id = p.customer_id
        """
    )
    try:
        with eng.connect() as conn:
            row = conn.execute(query).mappings().first()
        return dict(row) if row else {}
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to query executive KPIs: {exc}") from exc


def get_churn_by_contract(engine: Engine | None = None) -> pd.DataFrame:
    """SQL query summarizing churn count, churn rate, and average charges by contract type."""
    eng = engine or get_engine()
    query = text(
        """
        SELECT
            b.contract AS Contract,
            COUNT(*) AS TotalCustomers,
            SUM(CASE WHEN b.churn_actual = 1 THEN 1 ELSE 0 END) AS ChurnedCustomers,
            ROUND(AVG(CAST(b.churn_actual AS REAL)) * 100.0, 2) AS ChurnRatePct,
            ROUND(AVG(b.monthly_charges), 2) AS AvgMonthlyCharges,
            ROUND(COALESCE(SUM(p.estimated_revenue_at_risk), 0.0), 2) AS EstimatedRevenueAtRisk
        FROM customer_billing b
        LEFT JOIN churn_predictions p ON b.customer_id = p.customer_id
        GROUP BY b.contract
        ORDER BY ChurnRatePct DESC
        """
    )
    try:
        with eng.connect() as conn:
            return pd.read_sql(query, conn)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to query churn by contract: {exc}") from exc


def get_revenue_at_risk_by_category(engine: Engine | None = None) -> pd.DataFrame:
    """SQL query aggregating customer count and estimated revenue at risk by risk category."""
    eng = engine or get_engine()
    query = text(
        """
        SELECT
            risk_category AS RiskCategory,
            COUNT(*) AS CustomerCount,
            ROUND(AVG(churn_probability) * 100.0, 2) AS AvgChurnProbPct,
            ROUND(SUM(estimated_revenue_at_risk), 2) AS EstimatedMonthlyRevenueAtRisk
        FROM churn_predictions
        GROUP BY risk_category
        ORDER BY EstimatedMonthlyRevenueAtRisk DESC
        """
    )
    try:
        with eng.connect() as conn:
            return pd.read_sql(query, conn)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to query revenue at risk summary: {exc}") from exc


def get_joined_customer_view(engine: Engine | None = None) -> pd.DataFrame:
    """Return full customer profile joined across all 4 normalized tables."""
    eng = engine or get_engine()
    query = text(
        """
        SELECT
            c.customer_id AS customerID,
            c.gender,
            c.senior_citizen AS SeniorCitizen,
            c.partner AS Partner,
            c.dependents AS Dependents,
            c.tenure,
            s.phone_service AS PhoneService,
            s.multiple_lines AS MultipleLines,
            s.internet_service AS InternetService,
            s.online_security AS OnlineSecurity,
            s.online_backup AS OnlineBackup,
            s.device_protection AS DeviceProtection,
            s.tech_support AS TechSupport,
            s.streaming_tv AS StreamingTV,
            s.streaming_movies AS StreamingMovies,
            b.contract AS Contract,
            b.paperless_billing AS PaperlessBilling,
            b.payment_method AS PaymentMethod,
            b.monthly_charges AS MonthlyCharges,
            b.total_charges AS TotalCharges,
            b.churn_actual AS Churn,
            p.churn_probability,
            p.predicted_churn,
            p.risk_category,
            p.estimated_revenue_at_risk,
            p.model_name
        FROM customers c
        INNER JOIN customer_services s ON c.customer_id = s.customer_id
        INNER JOIN customer_billing b ON c.customer_id = b.customer_id
        LEFT JOIN churn_predictions p ON c.customer_id = p.customer_id
        """
    )
    try:
        with eng.connect() as conn:
            return pd.read_sql(query, conn)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to load joined customer view: {exc}") from exc
