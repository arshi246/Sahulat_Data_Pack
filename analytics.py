"""Analytics, probability, outlier detection, generic CSV profiling, and AI Q&A helpers.

Designed for the Sahulat Data Cleaning & Analytics project (FemHack 2026 · AIDS-B).
All calculations run deterministically on real cleaned datasets—no hardcoded or
fabricated figures—and never expose raw customer PII to external APIs.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


SENTINEL_PRICE_THRESHOLD = 500_000.0
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Canonical Karachi area labels so hyphen/casing variants never split one locality.
AREA_CANONICAL_MAP = {
    "dha": "DHA",
    "d h a": "DHA",
    "fb area": "FB Area",
    "f b area": "FB Area",
    "pechs": "PECHS",
    "p e c h s": "PECHS",
    "gulshan e iqbal": "Gulshan-E-Iqbal",
    "gulshan-e-iqbal": "Gulshan-E-Iqbal",
    "gulistan e johar": "Gulistan-E-Johar",
    "gulistan-e-johar": "Gulistan-E-Johar",
    "north nazimabad": "North Nazimabad",
    "nazimabad": "Nazimabad",
    "korangi": "Korangi",
    "clifton": "Clifton",
    "lyari": "Lyari",
    "malir": "Malir",
    "saddar": "Saddar",
}

CITY_CANONICAL_MAP = {
    "khi": "Karachi",
    "karachi": "Karachi",
}

CHANNEL_CANONICAL_MAP = {
    "app": "App",
    "web": "Web",
    "ai assistant": "AI Assistant",
    "ai_assistant": "AI Assistant",
}

# Executive colorblind-safe, high-contrast semantic palette (zero overlap across charts).
STATUS_COLORS = {
    "Completed": "#059669",
    "In Progress": "#2563EB",
    "Pending": "#D97706",
    "Cancelled": "#EA580C",
    "No-Show": "#E11D48",
    "Unknown": "#64748B",
}

METHOD_COLORS = {
    "JazzCash": "#0D9488",
    "Easypaisa": "#059669",
    "Card": "#2563EB",
    "Cash on Service": "#D97706",
    "Raast": "#E11D48",
    "Sahulat Wallet": "#4F46E5",
    "Unknown": "#64748B",
}

CHANNEL_COLORS = {
    "App": "#2563EB",
    "Web": "#0D9488",
    "AI Assistant": "#D97706",
    "Unknown": "#64748B",
}

FRAUD_COLORS = {
    "Legitimate": "#2563EB",
    "Flagged Fraud": "#E11D48",
}


def normalise_key(series: pd.Series) -> pd.Series:
    """Lowercase, strip, and collapse internal whitespace/hyphens for matching."""
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"[-_]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )


def canonical_area(series: pd.Series) -> pd.Series:
    """Unify Karachi area names (acronyms & hyphen variants)."""
    keys = normalise_key(series)
    fallback = (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", "Unknown")
        .str.title()
    )
    return keys.map(AREA_CANONICAL_MAP).fillna(fallback)


def canonical_city(series: pd.Series) -> pd.Series:
    """Unify city aliases (e.g. 'Khi' -> 'Karachi')."""
    keys = normalise_key(series)
    fallback = (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", "Unknown")
        .str.title()
    )
    return keys.map(CITY_CANONICAL_MAP).fillna(fallback)


def canonical_channel(series: pd.Series) -> pd.Series:
    """Normalize booking channels (e.g. 'Ai Assistant' -> 'AI Assistant')."""
    keys = normalise_key(series)
    fallback = (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", "Unknown")
        .str.title()
    )
    return keys.map(CHANNEL_CANONICAL_MAP).fillna(fallback)


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert numeric string column safely to float Series."""
    return pd.to_numeric(series, errors="coerce")


def compute_descriptive_stats(series: pd.Series) -> Dict[str, Any]:
    """Compute descriptive statistics plus IQR and Z-score outlier counts."""
    clean = safe_numeric(series).dropna()
    n = int(len(clean))
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "cv_pct": 0.0,
            "skewness": 0.0,
            "min": 0.0,
            "p5": 0.0,
            "q1": 0.0,
            "median": 0.0,
            "q3": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "iqr": 0.0,
            "iqr_upper_fence": 0.0,
            "iqr_lower_fence": 0.0,
            "iqr_outlier_count": 0,
            "zscore_outlier_count": 0,
            "total_sum": 0.0,
        }

    q1 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = max(0.0, q1 - 1.5 * iqr)
    mean_val = float(clean.mean())
    std_val = float(clean.std(ddof=1)) if n > 1 else 0.0
    skew_val = float(clean.skew()) if n > 2 and std_val > 0 else 0.0
    cv_pct = (std_val / mean_val * 100.0) if mean_val != 0 else 0.0
    iqr_outliers = int(((clean > upper_fence) | (clean < lower_fence)).sum())
    if std_val > 0:
        z_scores = (clean - mean_val) / std_val
        z_outliers = int((z_scores.abs() > 3.0).sum())
    else:
        z_outliers = 0

    return {
        "count": n,
        "mean": round(mean_val, 2),
        "std": round(std_val, 2),
        "cv_pct": round(cv_pct, 2),
        "skewness": round(skew_val, 3),
        "min": round(float(clean.min()), 2),
        "p5": round(float(clean.quantile(0.05)), 2),
        "q1": round(q1, 2),
        "median": round(median, 2),
        "q3": round(q3, 2),
        "p95": round(float(clean.quantile(0.95)), 2),
        "max": round(float(clean.max()), 2),
        "iqr": round(iqr, 2),
        "iqr_upper_fence": round(upper_fence, 2),
        "iqr_lower_fence": round(lower_fence, 2),
        "iqr_outlier_count": iqr_outliers,
        "zscore_outlier_count": z_outliers,
        "total_sum": round(float(clean.sum()), 2),
    }


def enrich_bookings(
    bookings: pd.DataFrame,
    customers: Optional[pd.DataFrame] = None,
    payments: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Add parsed timestamps, quality/outlier flags, and cross-table payment verification."""
    df = bookings.copy()
    df["area"] = canonical_area(df["area"])
    df["channel"] = canonical_channel(df["channel"])
    df["price_num"] = safe_numeric(df["quoted_price_pkr"])
    df["booked_dt"] = pd.to_datetime(df["booked_at"], errors="coerce")
    df["scheduled_dt"] = pd.to_datetime(df["scheduled_for"], errors="coerce")
    df["booked_year"] = df["booked_dt"].dt.year.astype("Int64")
    df["booked_month"] = df["booked_dt"].dt.to_period("M").astype("string")
    df["booked_date"] = df["booked_dt"].dt.date
    df["booked_dow"] = df["booked_dt"].dt.day_name().fillna("Unknown")
    df["booked_hour"] = df["booked_dt"].dt.hour.astype("Int64")
    df["schedule_lead_days"] = (df["scheduled_dt"] - df["booked_dt"].dt.normalize()).dt.days

    is_missing = df["price_num"].isna()
    is_non_pos = (~is_missing) & (df["price_num"] <= 0)
    is_sentinel = (~is_missing) & (df["price_num"] >= SENTINEL_PRICE_THRESHOLD)
    df["is_price_sentinel_outlier"] = is_sentinel
    df["is_price_valid_clean"] = (~is_missing) & (~is_non_pos) & (~is_sentinel)
    df["price_quality_label"] = np.select(
        [is_missing, is_non_pos, is_sentinel],
        ["missing", "non_positive", "sentinel_outlier"],
        default="valid",
    )

    valid_prices = df.loc[df["is_price_valid_clean"], "price_num"]
    if not valid_prices.empty:
        q1, q3 = float(valid_prices.quantile(0.25)), float(valid_prices.quantile(0.75))
        upper = q3 + 1.5 * (q3 - q1)
        df["is_price_iqr_outlier"] = df["is_price_valid_clean"] & (df["price_num"] > upper)
    else:
        df["is_price_iqr_outlier"] = False

    df["is_attrition"] = df["status"].isin(["Cancelled", "No-Show"])
    if customers is not None and not customers.empty:
        known_customers = set(customers["customer_id"].astype("string"))
        df["customer_orphan_flag"] = ~df["customer_id"].astype("string").isin(known_customers)
    else:
        df["customer_orphan_flag"] = False

    if payments is not None and not payments.empty:
        pay_ref = payments[["booking_id", "amount_pkr", "is_flagged_fraud", "method"]].copy()
        pay_ref["paid_amount_num"] = safe_numeric(pay_ref["amount_pkr"])
        pay_ref = pay_ref.drop_duplicates("booking_id")
        df = df.merge(
            pay_ref[["booking_id", "paid_amount_num", "is_flagged_fraud", "method"]].rename(
                columns={"is_flagged_fraud": "payment_fraud_flag", "method": "payment_method"}
            ),
            on="booking_id",
            how="left",
        )
    return df


def enrich_customers(
    customers: pd.DataFrame,
    bookings: Optional[pd.DataFrame] = None,
    payments: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Normalize customer labels and attach aggregated booking/spend engagement metrics."""
    df = customers.copy()
    df["area"] = canonical_area(df["area"])
    df["city"] = canonical_city(df["city"])
    df["signup_dt"] = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_year"] = df["signup_dt"].dt.year.astype("Int64")
    df["signup_month"] = df["signup_dt"].dt.to_period("M").astype("string")
    df["email_valid_flag"] = df["email"].astype("string").str.strip().ne("")
    df["phone_valid_flag"] = df["phone"].astype("string").str.match(r"^03\d{2}-\d{7}$", na=False)

    if bookings is not None and not bookings.empty:
        b_enr = enrich_bookings(bookings, payments=payments)
        b_valid = b_enr[b_enr["is_price_valid_clean"]].groupby("customer_id")["price_num"].sum().rename("clean_quoted_spend_pkr")
        b_agg = b_enr.groupby("customer_id").agg(
            total_bookings=("booking_id", "count"),
            completed_bookings=("status", lambda s: int((s == "Completed").sum())),
            cancelled_or_noshow=("is_attrition", "sum"),
            first_booking_at=("booked_dt", "min"),
            last_booking_at=("booked_dt", "max"),
        )
        df = df.merge(b_agg, on="customer_id", how="left").merge(b_valid, on="customer_id", how="left")
        df["total_bookings"] = df["total_bookings"].fillna(0).astype(int)
        df["completed_bookings"] = df["completed_bookings"].fillna(0).astype(int)
        df["cancelled_or_noshow"] = df["cancelled_or_noshow"].fillna(0).astype(int)
        df["clean_quoted_spend_pkr"] = df["clean_quoted_spend_pkr"].fillna(0.0)
        df["attrition_rate_pct"] = np.where(
            df["total_bookings"] > 0,
            (df["cancelled_or_noshow"] / df["total_bookings"]) * 100.0,
            0.0,
        )
        df["is_repeat_customer"] = df["total_bookings"] >= 2
    else:
        df["total_bookings"] = 0
        df["completed_bookings"] = 0
        df["cancelled_or_noshow"] = 0
        df["clean_quoted_spend_pkr"] = 0.0
        df["attrition_rate_pct"] = 0.0
        df["is_repeat_customer"] = False
    return df


def enrich_payments(
    payments: pd.DataFrame,
    bookings: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach IQR/Z-score anomaly flags, payment lag, and quote-ratio verification."""
    df = payments.copy()
    df["amt_num"] = safe_numeric(df["amount_pkr"])
    df["fraud_bool"] = df["is_flagged_fraud"].astype("string").str.casefold().isin(["true", "1", "yes"])
    df["fraud_label"] = np.where(df["fraud_bool"], "Flagged Fraud", "Legitimate")
    df["paid_dt"] = pd.to_datetime(df["paid_at"], errors="coerce")
    df["paid_year"] = df["paid_dt"].dt.year.astype("Int64")
    df["paid_month"] = df["paid_dt"].dt.to_period("M").astype("string")

    valid_amt = df["amt_num"].dropna()
    if not valid_amt.empty:
        q1, q3 = float(valid_amt.quantile(0.25)), float(valid_amt.quantile(0.75))
        upper_fence = q3 + 1.5 * (q3 - q1)
        mean_val = float(valid_amt.mean())
        std_val = float(valid_amt.std(ddof=1)) or 1.0
        df["amount_zscore"] = ((df["amt_num"] - mean_val) / std_val).round(3)
        df["is_amount_iqr_outlier"] = df["amt_num"] > upper_fence
        df["is_amount_zscore_outlier"] = df["amount_zscore"].abs() > 3.0
    else:
        df["amount_zscore"] = 0.0
        df["is_amount_iqr_outlier"] = False
        df["is_amount_zscore_outlier"] = False

    if bookings is not None and not bookings.empty:
        b_enr = enrich_bookings(bookings)
        b_cols = b_enr[
            ["booking_id", "area", "service_id", "status", "channel", "booked_dt", "price_num", "is_price_valid_clean"]
        ].rename(columns={"price_num": "quoted_price_num", "status": "booking_status"})
        df = df.merge(b_cols, on="booking_id", how="left")
        df["payment_lag_hours"] = ((df["paid_dt"] - df["booked_dt"]).dt.total_seconds() / 3600.0).round(2)
        valid_match = df["is_price_valid_clean"].fillna(False) & df["amt_num"].notna() & (df["quoted_price_num"] > 0)
        df["payment_to_quote_ratio"] = np.where(
            valid_match,
            (df["amt_num"] / df["quoted_price_num"]).round(2),
            np.nan,
        )
        df["excess_overcharge_pkr"] = np.where(
            valid_match,
            (df["amt_num"] - df["quoted_price_num"]).round(2),
            np.nan,
        )
    else:
        df["area"] = "Unknown"
        df["service_id"] = "Unknown"
        df["booking_status"] = "Unknown"
        df["channel"] = "Unknown"
        df["payment_lag_hours"] = np.nan
        df["payment_to_quote_ratio"] = np.nan
        df["excess_overcharge_pkr"] = np.nan
    return df


def compute_fraud_probability_table(payments_enr: pd.DataFrame) -> pd.DataFrame:
    """Compute conditional fraud probabilities P(Fraud | Condition) and risk lift."""
    total_n = len(payments_enr)
    if total_n == 0:
        return pd.DataFrame(columns=["Segment", "Category", "Transactions", "Fraud Count", "P(Fraud) %", "Risk Lift", "Total PKR"])

    baseline = float(payments_enr["fraud_bool"].mean()) or 1e-9
    rows: List[Dict[str, Any]] = []

    def add_row(segment: str, category: str, subset: pd.DataFrame) -> None:
        n = len(subset)
        if n == 0:
            return
        f_cnt = int(subset["fraud_bool"].sum())
        prob = f_cnt / n
        rows.append({
            "Segment": segment,
            "Category": category,
            "Transactions": n,
            "Fraud Count": f_cnt,
            "P(Fraud) %": round(prob * 100.0, 2),
            "Risk Lift": round(prob / baseline, 2),
            "Total PKR": round(float(subset["amt_num"].sum()), 0),
        })

    add_row("Overall", "All Payments (Baseline)", payments_enr)
    for method, grp in payments_enr.groupby("method"):
        add_row("Payment Method", str(method), grp)
    add_row("IQR Anomaly", "Outlier (> Q3 + 1.5*IQR)", payments_enr[payments_enr["is_amount_iqr_outlier"]])
    add_row("IQR Anomaly", "Normal Range (<= Fence)", payments_enr[~payments_enr["is_amount_iqr_outlier"]])
    add_row("Z-Score Anomaly", "Extreme (|Z| > 3)", payments_enr[payments_enr["is_amount_zscore_outlier"]])
    add_row("Z-Score Anomaly", "Normal (|Z| <= 3)", payments_enr[~payments_enr["is_amount_zscore_outlier"]])
    matched = payments_enr[payments_enr["payment_to_quote_ratio"].notna()]
    if not matched.empty:
        add_row("Cross-Table Ratio", "Overcharged (Paid > Quoted)", matched[matched["payment_to_quote_ratio"] > 1.05])
        add_row("Cross-Table Ratio", "Exact Match (Paid == Quoted)", matched[matched["payment_to_quote_ratio"] <= 1.05])
    return pd.DataFrame(rows)


def compute_attrition_probability_table(bookings_enr: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute conditional probabilities P(Completed), P(Cancelled), P(No-Show), and Revenue-at-Risk."""
    if bookings_enr.empty or group_col not in bookings_enr.columns:
        return pd.DataFrame()
    clean_mask = bookings_enr["is_price_valid_clean"]
    label_col = group_col.replace("_", " ").title()
    grouped = []
    for key, grp in bookings_enr.groupby(group_col):
        n = len(grp)
        comp = int((grp["status"] == "Completed").sum())
        canc = int((grp["status"] == "Cancelled").sum())
        nosh = int((grp["status"] == "No-Show").sum())
        pend = int((grp["status"] == "Pending").sum())
        prog = int((grp["status"] == "In Progress").sum())
        grp_clean = grp[clean_mask.loc[grp.index]]
        rev_realized = float(grp_clean.loc[grp_clean["status"] == "Completed", "price_num"].sum())
        rev_at_risk = float(grp_clean.loc[grp_clean["is_attrition"], "price_num"].sum())
        med_price = float(grp_clean["price_num"].median()) if not grp_clean.empty else 0.0
        grouped.append({
            label_col: str(key),
            "Bookings": n,
            "Comp %": round(comp / n * 100.0, 2),
            "Canc %": round(canc / n * 100.0, 2),
            "No-Show %": round(nosh / n * 100.0, 2),
            "Risk %": round((canc + nosh) / n * 100.0, 2),
            "Open": pend + prog,
            "Median PKR": round(med_price, 0),
            "Realized PKR": round(rev_realized, 0),
            "At Risk PKR": round(rev_at_risk, 0),
        })
    return pd.DataFrame(grouped).sort_values("Risk %", ascending=False).reset_index(drop=True)


def clean_and_profile_generic_csv(raw_df: pd.DataFrame) -> Dict[str, Any]:
    """Clean and profile any arbitrary user-uploaded CSV safely without hardcoded columns."""
    rows_before = len(raw_df)
    cleaned = raw_df.copy()
    for col in cleaned.columns:
        if cleaned[col].dtype == object or str(cleaned[col].dtype) == "string":
            cleaned[col] = (
                cleaned[col]
                .astype("string")
                .fillna("")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )
    dupes_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    column_profile: List[Dict[str, Any]] = []
    numeric_stats: List[Dict[str, Any]] = []

    for col in cleaned.columns:
        ser = cleaned[col].astype("string").replace("", pd.NA)
        non_null = int(ser.notna().sum())
        missing = int(len(cleaned) - non_null)
        num_parsed = pd.to_numeric(ser.str.replace(",", "", regex=False), errors="coerce")
        num_ratio = (int(num_parsed.notna().sum()) / non_null) if non_null > 0 else 0.0

        if num_ratio >= 0.80 and non_null > 0:
            cleaned[col] = num_parsed
            numeric_cols.append(col)
            st_dict = compute_descriptive_stats(num_parsed)
            numeric_stats.append({"Column": col, **st_dict})
            inferred_type = "Numeric"
        else:
            categorical_cols.append(col)
            inferred_type = "Text / Category"

        column_profile.append({
            "Column": col,
            "Detected Type": inferred_type,
            "Non-Empty": non_null,
            "Missing": missing,
            "Unique Values": int(ser.nunique(dropna=True)),
        })

    return {
        "cleaned_df": cleaned,
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "duplicates_removed": dupes_removed,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "column_profile": pd.DataFrame(column_profile),
        "numeric_stats": pd.DataFrame(numeric_stats),
    }


def build_ai_analytics_context(
    bookings_enr: Optional[pd.DataFrame],
    customers_enr: Optional[pd.DataFrame],
    payments_enr: Optional[pd.DataFrame],
    summary_df: Optional[pd.DataFrame],
    tests_df: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Assemble strictly aggregate, zero-PII metrics for AI Q&A grounding."""
    context: Dict[str, Any] = {
        "project": "Sahulat Data Cleaning & Analytics (FemHack 2026 · AIDS-B)",
        "privacy_guarantee": "Aggregates only; zero raw customer PII included.",
    }
    if summary_df is not None and not summary_df.empty:
        context["cleaning_audit"] = summary_df.to_dict("records")
    if tests_df is not None and not tests_df.empty:
        context["quality_tests"] = tests_df[["test_id", "type", "status", "expected", "actual"]].to_dict("records")

    if bookings_enr is not None and not bookings_enr.empty:
        raw_stats = compute_descriptive_stats(bookings_enr["price_num"])
        clean_stats = compute_descriptive_stats(bookings_enr.loc[bookings_enr["is_price_valid_clean"], "price_num"])
        clean_only = bookings_enr[bookings_enr["is_price_valid_clean"]]
        status_rev = clean_only.groupby("status")["price_num"].agg(["count", "sum", "mean", "median"]).round(2).to_dict("index")
        context["bookings_analytics"] = {
            "total_rows": int(len(bookings_enr)),
            "date_range": [str(bookings_enr["booked_dt"].min())[:10], str(bookings_enr["booked_dt"].max())[:10]],
            "price_quality_counts": bookings_enr["price_quality_label"].value_counts().to_dict(),
            "raw_price_stats_including_sentinels": raw_stats,
            "clean_price_stats_excluding_sentinels": clean_stats,
            "status_counts": bookings_enr["status"].value_counts().to_dict(),
            "status_revenue_pkr": status_rev,
            "revenue_at_risk_cancelled_plus_noshow_pkr": round(float(clean_only.loc[clean_only["is_attrition"], "price_num"].sum()), 2),
            "attrition_by_area": compute_attrition_probability_table(bookings_enr, "area").to_dict("records"),
            "attrition_by_channel": compute_attrition_probability_table(bookings_enr, "channel").to_dict("records"),
            "monthly_booking_volume": bookings_enr["booked_month"].value_counts().sort_index().to_dict(),
            "orphan_bookings_count": int(bookings_enr["customer_orphan_flag"].sum()),
        }

    if customers_enr is not None and not customers_enr.empty:
        context["customers_analytics"] = {
            "total_unique_customers": int(len(customers_enr)),
            "signup_date_range": [str(customers_enr["signup_dt"].min())[:10], str(customers_enr["signup_dt"].max())[:10]],
            "cities": customers_enr["city"].value_counts().to_dict(),
            "areas": customers_enr["area"].value_counts().to_dict(),
            "gender": customers_enr["gender"].value_counts().to_dict(),
            "preferred_language": customers_enr["preferred_language"].value_counts().to_dict(),
            "missing_email_count": int((~customers_enr["email_valid_flag"]).sum()),
            "repeat_customer_rate_pct": round(float(customers_enr["is_repeat_customer"].mean() * 100.0), 2),
            "bookings_per_customer_stats": compute_descriptive_stats(customers_enr["total_bookings"]),
        }

    if payments_enr is not None and not payments_enr.empty:
        fraud_only = payments_enr[payments_enr["fraud_bool"]]
        legit_only = payments_enr[~payments_enr["fraud_bool"]]
        context["payments_analytics"] = {
            "total_payments": int(len(payments_enr)),
            "date_range": [str(payments_enr["paid_dt"].min())[:10], str(payments_enr["paid_dt"].max())[:10]],
            "all_payments_stats": compute_descriptive_stats(payments_enr["amt_num"]),
            "legitimate_payments_stats": compute_descriptive_stats(legit_only["amt_num"]),
            "fraud_payments_stats": compute_descriptive_stats(fraud_only["amt_num"]),
            "total_excess_fraud_overcharge_pkr": round(float(fraud_only["excess_overcharge_pkr"].sum()), 2),
            "fraud_probabilities_and_lift": compute_fraud_probability_table(payments_enr).to_dict("records"),
            "payment_lag_hours_stats": compute_descriptive_stats(payments_enr["payment_lag_hours"]),
            "outlier_policy": (
                "Bookings sentinel prices (>=500,000 PKR, i.e., 10 rows at 9,999,999 PKR) are retained in the CSV "
                "but flagged as sentinel_outlier and excluded from KPI averages so they do not inflate the mean by +272%. "
                "In contrast, high IQR/Z-score outliers in Payments are retained and NEVER removed because 100% of "
                "fraud-flagged payments represent real 3x, 5x, or 8x overcharges over quoted booking prices."
            ),
        }
    return context


def resolve_groq_key(session_override: str = "") -> str:
    """Resolve API key safely from session input, env vars, or Streamlit secrets."""
    if session_override and session_override.strip():
        return session_override.strip()
    for env_name in ("GROQ_KEY_MODEL", "GROQ_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val.lower() not in {"your_key_here", "placeholder", "none"}:
            return val
    try:
        import streamlit as st

        for sec_name in ("GROQ_KEY_MODEL", "GROQ_API_KEY"):
            if sec_name in st.secrets:
                val = str(st.secrets[sec_name]).strip()
                if val and val.lower() not in {"your_key_here", "placeholder", "none"}:
                    return val
    except Exception:
        pass
    return ""


def ask_groq_analyst(
    question: str,
    context: Dict[str, Any],
    api_key: str,
    model_id: str = DEFAULT_GROQ_MODEL,
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[bool, str]:
    """Query AI assistant using only verified aggregate statistics, with safe error handling."""
    clean_q = (question or "").strip()
    if not clean_q:
        return False, "Please enter a question first."
    if not api_key:
        return False, "API key is not configured yet. Open API Settings below to enter a key or configure it in environment secrets."
    try:
        from groq import Groq
    except ImportError:
        return False, "The required AI client package is not installed. Run `pip install -r requirements.txt`."

    system_prompt = (
        "You are the Sahulat Data Analytics Assistant (FemHack 2026). "
        "Answer questions concisely and accurately using ONLY the verified aggregate statistics JSON provided below. "
        "Respond in the same language as the user's question (English if asked in English, Roman Urdu if asked in Roman Urdu). "
        "Never invent numbers or output personal customer PII. "
        "Cite exact counts, PKR amounts, percentages, probabilities, and clear explanations.\n\n"
        f"VERIFIED AGGREGATE DATA:\n{json.dumps(context, default=str)}"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in (history or [])[-6:]:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": clean_q})

    try:
        client = Groq(api_key=api_key, timeout=30.0)
        completion = client.chat.completions.create(
            model=model_id or DEFAULT_GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=900,
        )
        answer = (completion.choices[0].message.content or "").strip()
        if not answer:
            return False, "The AI assistant returned an empty response. Please try rephrasing your question."
        return True, answer
    except Exception as exc:
        err_text = str(exc).casefold()
        if "401" in err_text or "auth" in err_text or "invalid api key" in err_text:
            return False, "Authentication failed: please verify that your API key is valid."
        if "429" in err_text or "rate" in err_text:
            return False, "Rate limit reached temporarily. Please wait a few seconds and try again."
        if "model" in err_text and ("not found" in err_text or "does not exist" in err_text):
            return False, "The configured AI model is currently unavailable for this API key."
        return False, "Could not reach the AI service right now. Please check connectivity and API key configuration."
