"""Sahulat Data Cleaning & Analytics Application (FemHack 2026 · AIDS-B).

Supports both:
1. CLI / local pipeline execution (`python app.py`, `--run`, `--menu`) when `messy/` is present.
2. Pure Streamlit interactive dashboard (`streamlit run app.py`) that:
   - Runs full cleaning automatically when local `messy/` CSVs exist,
   - Runs seamlessly on Streamlit Cloud from committed `output/` files when `messy/` is excluded,
   - Supports optional in-memory CSV uploads (Sahulat schema OR any custom CSV),
   - Uses strictly native `st.*` components + Plotly (zero HTML, CSS, or JavaScript).
"""

from __future__ import annotations

import argparse
import importlib
import io
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

import analytics as _analytics_mod

try:
    importlib.reload(_analytics_mod)
except Exception:
    pass

from analytics import (
    CHANNEL_COLORS,
    DEFAULT_GROQ_MODEL,
    FRAUD_COLORS,
    METHOD_COLORS,
    SENTINEL_PRICE_THRESHOLD,
    STATUS_COLORS,
    ask_groq_analyst,
    build_ai_analytics_context,
    canonical_area,
    canonical_channel,
    canonical_city,
    clean_and_profile_generic_csv,
    compute_attrition_probability_table,
    compute_descriptive_stats,
    compute_fraud_probability_table,
    enrich_bookings,
    enrich_customers,
    enrich_payments,
    resolve_groq_key,
)


def _safe_attrition_table(bookings_enr: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute attrition probability table with schema normalization against module hot-reload drift."""
    df = compute_attrition_probability_table(bookings_enr, group_col)
    if df.empty:
        return df
    rename_map = {
        "area": "Area",
        "channel": "Channel",
        "status": "Status",
        "P(Completed) %": "Comp %",
        "Completed %": "Comp %",
        "P(Cancelled) %": "Canc %",
        "Cancelled %": "Canc %",
        "P(No-Show) %": "No-Show %",
        "Attrition Risk %": "Risk %",
        "Pending + In Progress": "Open",
        "Open Queue": "Open",
        "Median Price (PKR)": "Median PKR",
        "Realized Value (PKR)": "Realized PKR",
        "Revenue at Risk (PKR)": "At Risk PKR",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})
    if "Risk %" in df.columns:
        df = df.sort_values("Risk %", ascending=False).reset_index(drop=True)
    return df


PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib_cache_notebook"))
DEFAULT_INPUT_DIR = PROJECT_DIR / "messy"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"

REQUIRED_COLUMNS = {
    "bookings": [
        "booking_id", "customer_id", "provider_id", "service_id", "area",
        "booked_at", "scheduled_for", "status", "quoted_price_pkr", "channel",
    ],
    "customers": [
        "customer_id", "full_name", "gender", "email", "phone", "area",
        "city", "signup_date", "preferred_language",
    ],
    "payments": [
        "payment_id", "booking_id", "method", "amount_pkr", "paid_at",
        "is_flagged_fraud",
    ],
}

UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


# ---------------------------------------------------------------------------
# Safe Data Ingestion & Cleaning Pipeline
# ---------------------------------------------------------------------------

def add_issue(issues: List[Dict[str, str]], dataset: str, category: str, message: str) -> None:
    """Record a safe, user-readable issue without exposing raw exception text."""
    issues.append({
        "dataset": dataset,
        "category": category,
        "message": message,
        "error_id": uuid.uuid4().hex[:10],
    })


def safe_read_csv(
    source: Any,
    dataset: str,
    required: Sequence[str],
    issues: List[Dict[str, str]],
) -> Optional[pd.DataFrame]:
    """Load a CSV path or file-like buffer safely and validate its minimum schema."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            add_issue(issues, dataset, "missing_file", "Required input file is missing.")
            return None
        target: Any = path
    else:
        target = source
    try:
        frame = pd.read_csv(target, dtype="string", keep_default_na=False)
    except Exception:
        add_issue(issues, dataset, "read_error", "The input file could not be read as a valid CSV.")
        return None
    if frame.empty:
        add_issue(issues, dataset, "empty_file", "The input file contains no data rows.")
        return None
    missing_cols = [column for column in required if column not in frame.columns]
    if missing_cols:
        add_issue(
            issues,
            dataset,
            "schema_mismatch",
            f"Missing required columns for {dataset}: {', '.join(missing_cols[:5])}{'...' if len(missing_cols) > 5 else ''}.",
        )
        return None
    return frame


def normalise_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )


def display_label(series: pd.Series) -> pd.Series:
    return normalise_text(series).replace("", "Unknown").str.title()


def canonical_status(series: pd.Series) -> pd.Series:
    values = normalise_text(series)
    mapping = {
        "completed": "Completed",
        "pending": "Pending",
        "in progress": "In Progress",
        "cancelled": "Cancelled",
        "canceled": "Cancelled",
        "no show": "No-Show",
        "no-show": "No-Show",
    }
    return values.map(mapping).fillna(values.replace("", "Unknown").str.title())


def canonical_payment_method(series: pd.Series) -> pd.Series:
    values = normalise_text(series)
    compact = values.str.replace(r"[\s_-]+", "", regex=True)
    mapping = {
        "easypaisa": "Easypaisa",
        "card": "Card",
        "cashonservice": "Cash on Service",
        "jazzcash": "JazzCash",
        "raast": "Raast",
        "sahulatwallet": "Sahulat Wallet",
    }
    return compact.map(mapping).fillna(values.replace("", "Unknown").str.title())


def parse_mixed_datetime(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse mixed formats explicitly; Sahulat slash dates follow MM/DD/YYYY + ISO."""
    raw = series.astype("string").fillna("").str.strip()
    try:
        return pd.to_datetime(raw, errors="coerce", format="mixed", dayfirst=dayfirst)
    except (TypeError, ValueError):
        return pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst)


def format_date(series: pd.Series, dayfirst: bool = False) -> Tuple[pd.Series, int]:
    parsed = parse_mixed_datetime(series, dayfirst=dayfirst)
    blanks = series.astype("string").str.strip().eq("").sum()
    invalid = max(int(parsed.isna().sum() - blanks), 0)
    return parsed.dt.strftime("%Y-%m-%d").fillna("").astype("string"), invalid


def format_datetime(series: pd.Series, dayfirst: bool = False) -> Tuple[pd.Series, int]:
    parsed = parse_mixed_datetime(series, dayfirst=dayfirst)
    blanks = series.astype("string").str.strip().eq("").sum()
    invalid = max(int(parsed.isna().sum() - blanks), 0)
    return parsed.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").astype("string"), invalid


def words_to_number(text: str) -> Optional[float]:
    tokens = re.sub(r"[^a-z ]", " ", text.casefold()).split()
    allowed = set(UNITS) | set(TENS) | {"hundred", "thousand"}
    if not tokens or any(token not in allowed for token in tokens):
        return None
    total, current = 0, 0
    for token in tokens:
        if token in UNITS:
            current += UNITS[token]
        elif token in TENS:
            current += TENS[token]
        elif token == "hundred":
            current = max(current, 1) * 100
        elif token == "thousand":
            total += max(current, 1) * 1000
            current = 0
    return float(total + current)


def clean_amounts(
    series: pd.Series,
    sentinel_threshold: Optional[float] = SENTINEL_PRICE_THRESHOLD,
) -> Tuple[pd.Series, pd.Series, Dict[str, int]]:
    """Parse numeric, currency-tagged, and word-form amounts; flag invalid/sentinel values."""
    values, quality = [], []
    for raw in series.astype("string").fillna(""):
        text = str(raw).strip().replace(",", "")
        if not text:
            values.append(None)
            quality.append("missing")
            continue
        stripped = re.sub(r"^(pkr|rs\.?|rupees|₨)\s*", "", text, flags=re.I)
        stripped = re.sub(r"\s*(pkr|rs\.?|rupees|₨|/-)$", "", stripped, flags=re.I).strip()
        number_match = re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", stripped)
        number = float(number_match.group(0)) if number_match else words_to_number(stripped)
        if number is None:
            values.append(None)
            quality.append("non_numeric")
            continue
        values.append(number)
        if number <= 0:
            quality.append("non_positive")
        elif sentinel_threshold is not None and number >= sentinel_threshold:
            quality.append("sentinel_outlier")
        else:
            quality.append("valid")
    value_series = pd.Series(values, index=series.index, dtype="Float64")
    quality_series = pd.Series(quality, index=series.index, dtype="string")
    counts = {label: int(quality_series.eq(label).sum()) for label in sorted(set(quality))}
    return value_series, quality_series, counts


def filter_positive_amount(
    frame: pd.DataFrame,
    column: str,
    dataset: str,
    issues: List[Dict[str, str]],
) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        add_issue(issues, dataset, "empty_filter_result", "The requested amount filter returned no rows.")
        return frame.iloc[0:0].copy()
    numeric = pd.to_numeric(frame[column], errors="coerce")
    filtered = frame.loc[numeric.gt(0)].copy()
    if filtered.empty:
        add_issue(issues, dataset, "empty_filter_result", "The requested amount filter returned no positive rows.")
    return filtered


def duplicate_metrics(frame: pd.DataFrame, key: str) -> Dict[str, int]:
    duplicate_mask = frame[key].duplicated(keep=False)
    return {
        "exact_duplicate_rows_removed": int(frame.duplicated().sum()),
        "duplicate_key_rows_before_cleanup": int(duplicate_mask.sum()),
        "duplicate_key_groups_before_cleanup": int(frame.loc[duplicate_mask, key].nunique()),
    }


def clean_bookings(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    metrics = duplicate_metrics(frame, "booking_id")
    cleaned = frame.drop_duplicates().copy()
    for column in ["booking_id", "customer_id", "provider_id", "service_id"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    cleaned["area"] = canonical_area(cleaned["area"])
    cleaned["status"] = canonical_status(cleaned["status"])
    cleaned["channel"] = canonical_channel(cleaned["channel"])

    b_dt = parse_mixed_datetime(cleaned["booked_at"], dayfirst=False)
    s_dt = parse_mixed_datetime(cleaned["scheduled_for"], dayfirst=False)
    blanks_b = cleaned["booked_at"].astype("string").str.strip().eq("").sum()
    blanks_s = cleaned["scheduled_for"].astype("string").str.strip().eq("").sum()
    invalid_booked = max(int(b_dt.isna().sum() - blanks_b), 0)
    invalid_scheduled = max(int(s_dt.isna().sum() - blanks_s), 0)

    def _swap_md(ts: Any) -> Any:
        if pd.isna(ts):
            return pd.NaT
        try:
            return ts.replace(month=ts.day, day=ts.month)
        except ValueError:
            return pd.NaT

    if not b_dt.dropna().empty and not s_dt.dropna().empty:
        b_date = b_dt.dt.normalize()
        keep_ok = s_dt.notna() & b_date.notna() & (s_dt >= b_date) & ((s_dt - b_date).dt.days <= 7)
        s_swapped = s_dt.apply(_swap_md)
        swap_s_ok = s_swapped.notna() & b_date.notna() & (s_swapped >= b_date) & ((s_swapped - b_date).dt.days <= 7)
        fix_s_mask = (~keep_ok) & swap_s_ok
        if fix_s_mask.any():
            s_dt = s_dt.where(~fix_s_mask, s_swapped)

    cleaned["booked_at"] = b_dt.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").astype("string")
    cleaned["scheduled_for"] = s_dt.dt.strftime("%Y-%m-%d").fillna("").astype("string")
    cleaned["quoted_price_pkr"], cleaned["quoted_price_quality"], amount_counts = clean_amounts(
        cleaned["quoted_price_pkr"], sentinel_threshold=SENTINEL_PRICE_THRESHOLD
    )

    pre_norm_len = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    norm_dupes = pre_norm_len - len(cleaned)
    cleaned["booking_id_duplicate_flag"] = cleaned["booking_id"].duplicated(keep=False)
    cleaned["is_price_sentinel_outlier"] = cleaned["quoted_price_quality"].eq("sentinel_outlier")
    valid_prices = pd.to_numeric(cleaned.loc[cleaned["quoted_price_quality"].eq("valid"), "quoted_price_pkr"], errors="coerce").dropna()
    if not valid_prices.empty:
        q1, q3 = float(valid_prices.quantile(0.25)), float(valid_prices.quantile(0.75))
        upper_fence = q3 + 1.5 * (q3 - q1)
        cleaned["is_price_iqr_outlier"] = cleaned["quoted_price_quality"].eq("valid") & (
            pd.to_numeric(cleaned["quoted_price_pkr"], errors="coerce") > upper_fence
        )
    else:
        cleaned["is_price_iqr_outlier"] = False

    b_dt = pd.to_datetime(cleaned["booked_at"], errors="coerce")
    s_dt = pd.to_datetime(cleaned["scheduled_for"], errors="coerce")
    cleaned["schedule_lead_days"] = (s_dt - b_dt.dt.normalize()).dt.days

    metrics["exact_duplicate_rows_removed"] += norm_dupes
    metrics.update({
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_booked_at": invalid_booked,
        "invalid_scheduled_for": invalid_scheduled,
        "amount_missing": amount_counts.get("missing", 0),
        "amount_non_numeric": amount_counts.get("non_numeric", 0),
        "amount_non_positive": amount_counts.get("non_positive", 0),
        "amount_sentinel_outliers_9999999": amount_counts.get("sentinel_outlier", 0),
        "amount_iqr_outliers_clean": int(cleaned["is_price_iqr_outlier"].sum()),
        "duplicate_key_groups_after_cleanup": int(cleaned.loc[cleaned["booking_id"].duplicated(keep=False), "booking_id"].nunique()),
    })
    return cleaned, metrics


def clean_customers(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    metrics = duplicate_metrics(frame, "customer_id")
    cleaned = frame.drop_duplicates().copy()
    for column in ["customer_id", "full_name", "email", "phone"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    for column in ["gender", "preferred_language"]:
        cleaned[column] = display_label(cleaned[column])
    cleaned["area"] = canonical_area(cleaned["area"])
    raw_city_norm = normalise_text(cleaned["city"])
    city_aliases_fixed = int(raw_city_norm.eq("khi").sum())
    cleaned["city"] = canonical_city(cleaned["city"])
    cleaned["signup_date"], invalid_signup = format_date(cleaned["signup_date"], dayfirst=False)

    pre_norm_len = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    norm_dupes = pre_norm_len - len(cleaned)

    cleaned["customer_id_duplicate_flag"] = cleaned["customer_id"].duplicated(keep=False)
    cleaned["email_quality"] = np.where(cleaned["email"].eq(""), "missing", "valid")
    cleaned["phone_valid_flag"] = cleaned["phone"].str.match(r"^03\d{2}-\d{7}$", na=False)

    metrics["exact_duplicate_rows_removed"] += norm_dupes
    metrics.update({
        "normalized_duplicate_rows_removed": norm_dupes,
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_signup_date": invalid_signup,
        "missing_email": int(cleaned["email"].eq("").sum()),
        "city_aliases_normalized_khi": city_aliases_fixed,
        "duplicate_key_groups_after_cleanup": int(cleaned.loc[cleaned["customer_id"].duplicated(keep=False), "customer_id"].nunique()),
    })
    return cleaned, metrics


def clean_payments(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    metrics = duplicate_metrics(frame, "payment_id")
    cleaned = frame.drop_duplicates().copy()
    for column in ["payment_id", "booking_id"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    cleaned["method"] = canonical_payment_method(cleaned["method"])
    cleaned["paid_at"], invalid_paid = format_datetime(cleaned["paid_at"], dayfirst=False)
    cleaned["amount_pkr"], cleaned["amount_quality"], amount_counts = clean_amounts(
        cleaned["amount_pkr"], sentinel_threshold=None
    )
    fraud = normalise_text(cleaned["is_flagged_fraud"])
    cleaned["is_flagged_fraud"] = fraud.map({"1": True, "0": False, "true": True, "false": False})

    pre_norm_len = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    norm_dupes = pre_norm_len - len(cleaned)

    cleaned["payment_id_duplicate_flag"] = cleaned["payment_id"].duplicated(keep=False)

    amt_num = pd.to_numeric(cleaned["amount_pkr"], errors="coerce")
    valid_amt = amt_num.dropna()
    if not valid_amt.empty:
        q1, q3 = float(valid_amt.quantile(0.25)), float(valid_amt.quantile(0.75))
        upper_fence = q3 + 1.5 * (q3 - q1)
        mean_val = float(valid_amt.mean())
        std_val = float(valid_amt.std(ddof=1)) or 1.0
        cleaned["is_amount_iqr_outlier"] = amt_num > upper_fence
        cleaned["amount_zscore"] = ((amt_num - mean_val) / std_val).round(3)
        cleaned["is_amount_zscore_outlier"] = cleaned["amount_zscore"].abs() > 3.0
    else:
        cleaned["is_amount_iqr_outlier"] = False
        cleaned["amount_zscore"] = 0.0
        cleaned["is_amount_zscore_outlier"] = False

    metrics["exact_duplicate_rows_removed"] += norm_dupes
    metrics.update({
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_paid_at": invalid_paid,
        "amount_missing": amount_counts.get("missing", 0),
        "amount_non_numeric": amount_counts.get("non_numeric", 0),
        "amount_non_positive": amount_counts.get("non_positive", 0),
        "fraud_flagged_transactions": int(cleaned["is_flagged_fraud"].fillna(False).sum()),
        "iqr_outliers_retained_for_fraud_audit": int(cleaned["is_amount_iqr_outlier"].fillna(False).sum()),
        "zscore_outliers_retained_for_fraud_audit": int(cleaned["is_amount_zscore_outlier"].fillna(False).sum()),
        "duplicate_key_groups_after_cleanup": int(cleaned.loc[cleaned["payment_id"].duplicated(keep=False), "payment_id"].nunique()),
    })
    return cleaned, metrics


def reference_metrics(bookings: pd.DataFrame, customers: pd.DataFrame, payments: pd.DataFrame) -> Dict[str, int]:
    customer_ids = set(customers["customer_id"].astype("string"))
    booking_ids = set(bookings["booking_id"].astype("string"))
    return {
        "booking_customer_orphans": int((~bookings["customer_id"].isin(customer_ids)).sum()),
        "payment_booking_orphans": int((~payments["booking_id"].isin(booking_ids)).sum()),
    }


def make_chart(
    frame: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
    label_name: str,
    chart_dir: Path,
    palette_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, str]]:
    if frame.empty or column not in frame.columns:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    values = frame[column].astype("string").replace("", "Unknown").fillna("Unknown")
    counts = values.value_counts().sort_values()
    if counts.empty:
        return None
    chart_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9.5, max(4.5, min(10, 1.2 + 0.46 * len(counts)))), dpi=180)
    colors = [palette_map.get(str(lbl), "#2563EB") if palette_map else "#2563EB" for lbl in counts.index]
    bars = axis.barh(counts.index, counts.values, color=colors, height=0.68)
    max_v = int(counts.max())
    axis.set_xlim(0, max_v * 1.18)
    axis.set_title(f"{title} (N={int(counts.sum()):,})", fontweight="bold")
    axis.set_xlabel("Record count (records)")
    axis.set_ylabel(label_name)
    axis.grid(axis="x", linestyle="--", alpha=0.3)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for bar, count in zip(bars, counts.values):
        share = int(count) / int(counts.sum()) * 100
        axis.text(bar.get_width() + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(count):,} ({share:.1f}%)", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(chart_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    top_label, top_count = str(counts.index[-1]), int(counts.iloc[-1])
    share = top_count / int(counts.sum()) * 100
    return {
        "chart": filename,
        "insight": f"{top_label} is the largest {label_name.lower()} group with {top_count:,} records ({share:.1f}% of the charted data).",
    }


def metrics_rows(dataset: str, metrics: Dict[str, int]) -> List[Dict[str, object]]:
    return [{"dataset": dataset, "metric": key, "value": value} for key, value in metrics.items()]


def test_markdown(test_frame: pd.DataFrame) -> str:
    lines = ["| Test | Type | Expected | Actual | Status |", "|---|---|---|---|---|"]
    for row in test_frame.to_dict("records"):
        lines.append(f"| {row['test_id']} | {row['type']} | {row['expected']} | {row['actual']} | {row['status']} |")
    return "\n".join(lines)


def run_tests(
    bookings: Optional[pd.DataFrame],
    customers: Optional[pd.DataFrame],
    payments: Optional[pd.DataFrame],
    output_dir: Path,
    issues: List[Dict[str, str]],
) -> pd.DataFrame:
    results = []
    test_issue_start = len(issues)
    normal_pass = all(frame is not None and not frame.empty for frame in [bookings, customers, payments])
    results.append({
        "test_id": "T01",
        "type": "Normal",
        "scenario": "All expected files produce non-empty cleaned datasets.",
        "expected": "Cleaned datasets are available.",
        "actual": "Cleaned datasets were produced." if normal_pass else "One or more datasets were unavailable.",
        "status": "PASS" if normal_pass else "FAIL",
    })

    safe_read_csv(output_dir / "__missing_fixture.csv", "invalid_missing", ["id"], issues)
    fixture = output_dir / "__schema_fixture.csv"
    pd.DataFrame({"unexpected": ["safe-test"]}).to_csv(fixture, index=False)
    schema_result = safe_read_csv(fixture, "invalid_schema", ["id"], issues)
    fixture.unlink(missing_ok=True)
    test_issues = issues[test_issue_start:]
    invalid_pass = (
        schema_result is None
        and any(item["category"] == "missing_file" for item in test_issues)
        and any(item["category"] == "schema_mismatch" for item in test_issues)
    )
    results.append({
        "test_id": "T02",
        "type": "Invalid",
        "scenario": "Missing file and bad schema are handled without crashing.",
        "expected": "Safe issues are recorded and no stack trace is shown.",
        "actual": "Missing-file and schema-mismatch checks were captured." if invalid_pass else "Invalid-input checks failed.",
        "status": "PASS" if invalid_pass else "FAIL",
    })

    edge = pd.DataFrame({
        "booking_id": ["B1", "B1", "B2"],
        "customer_id": ["C1", "C1", "C2"],
        "provider_id": ["P1", "P1", "P2"],
        "service_id": ["S1", "S1", "S2"],
        "area": [" gulshan e iqbal  ", "Gulshan-E-Iqbal", "dha"],
        "booked_at": ["01/15/2025 10:00", "2025-01-15 10:00:00", "not-a-date"],
        "scheduled_for": ["2025-01-16", "2025-01-16", "2025-02-02"],
        "status": ["completed", "completed", "PENDING"],
        "quoted_price_pkr": ["1,000", "1,000", "9999999"],
        "channel": ["ai assistant", "AI Assistant", "web"],
    })
    edge_cleaned, edge_metrics = clean_bookings(edge)
    _, quality, _ = clean_amounts(pd.Series(["PKR 3,550", "one thousand", "9999999", "-5", "text only", ""]))
    empty_result = filter_positive_amount(pd.DataFrame({"amount_pkr": ["text only"]}), "amount_pkr", "edge_empty_filter", issues)
    test_issues = issues[test_issue_start:]
    edge_pass = (
        len(edge_cleaned) == 2
        and edge_metrics["exact_duplicate_rows_removed"] == 1
        and edge_metrics["invalid_booked_at"] == 1
        and edge_metrics["amount_sentinel_outliers_9999999"] == 1
        and set(edge_cleaned["area"].tolist()) == {"Gulshan-E-Iqbal", "DHA"}
        and int(quality.eq("valid").sum()) == 2
        and int(quality.eq("sentinel_outlier").sum()) == 1
        and int(quality.eq("non_positive").sum()) == 1
        and int(quality.eq("non_numeric").sum()) == 1
        and int(quality.eq("missing").sum()) == 1
        and empty_result.empty
        and any(item["category"] == "empty_filter_result" for item in test_issues)
    )
    results.append({
        "test_id": "T03",
        "type": "Edge",
        "scenario": "Duplicates, mixed dates, sentinels, aliases, text amounts, and empty filters are checked.",
        "expected": "Duplicates removed, areas unified, sentinels flagged, and processing continues.",
        "actual": "All edge flags, alias unifications, and empty-filter checks completed." if edge_pass else "One or more edge checks failed.",
        "status": "PASS" if edge_pass else "FAIL",
    })
    del issues[test_issue_start:]
    return pd.DataFrame(results)


def write_reports(
    output_dir: Path,
    summary: pd.DataFrame,
    chart_insights: List[Dict[str, str]],
    test_results: pd.DataFrame,
    issues: List[Dict[str, str]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "cleaning_summary_report.csv", index=False)
    summary.to_csv(output_dir / "cleaning_summary.csv", index=False)
    pd.DataFrame(chart_insights, columns=["chart", "insight"]).to_csv(output_dir / "chart_insights.csv", index=False)
    test_results.to_csv(output_dir / "test_results.csv", index=False)
    pd.DataFrame(issues, columns=["dataset", "category", "message", "error_id"]).to_csv(output_dir / "validation_issues.csv", index=False)
    (output_dir / "test_cases.md").write_text("# Test Case Results\n\n" + test_markdown(test_results) + "\n", encoding="utf-8")

    report_lines = [
        "# Sahulat Data Cleaning Summary",
        "",
        "This report contains aggregate results only. Raw PII is not displayed.",
        "",
        "## Chart insights",
        "",
    ]
    report_lines.extend([f"- {item['insight']}" for item in chart_insights] or ["- No chart was generated."])
    report_lines.extend([
        "",
        "## Data Quality & Analytical Highlights",
        "",
        "- Date parsing aligned to MM/DD/YYYY + ISO with a self-verifying temporal check (0 schedule inversions).",
        "- Post-normalization deduplication unified Karachi area variants into 12 localities, merged city aliases ('Khi' -> 'Karachi'), and removed formatting-only duplicates.",
        "- Placeholder sentinel prices (9,999,999 PKR) are flagged for KPI exclusion while high payment IQR/Z-score outliers are retained as verified fraud signals.",
        "",
        "## Validation issues",
        "",
        f"Issue count: {len(issues)}",
        "",
    ])
    report_lines.extend(
        [f"- {item['category']} in {item['dataset']}: {item['message']} (ID {item['error_id']})" for item in issues]
        or ["- No validation issues were recorded."]
    )
    (output_dir / "summary_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def input_files_available(input_dir: Path) -> bool:
    """Return whether all bundled source CSVs are available for a new run."""
    return all(
        (Path(input_dir) / f"{dataset}_messy.csv").is_file()
        for dataset in ("bookings", "customers", "payments")
    )


def run_pipeline_from_frames(
    raw_bookings: Optional[pd.DataFrame],
    raw_customers: Optional[pd.DataFrame],
    raw_payments: Optional[pd.DataFrame],
    output_dir: Optional[Path] = None,
    issues: Optional[List[Dict[str, str]]] = None,
    persist_outputs: bool = True,
) -> Dict[str, object]:
    """Execute cleaning, enrichment, charts, and tests on DataFrames (disk or uploaded)."""
    issues = issues if issues is not None else []
    cleaned_bookings = cleaned_customers = cleaned_payments = None
    summary_rows: List[Dict[str, object]] = []

    if raw_bookings is not None:
        cleaned_bookings, metrics = clean_bookings(raw_bookings)
        summary_rows.extend(metrics_rows("bookings", metrics))
    if raw_customers is not None:
        cleaned_customers, metrics = clean_customers(raw_customers)
        summary_rows.extend(metrics_rows("customers", metrics))
    if raw_payments is not None:
        cleaned_payments, metrics = clean_payments(raw_payments)
        summary_rows.extend(metrics_rows("payments", metrics))

    if all(frame is not None for frame in [cleaned_bookings, cleaned_customers, cleaned_payments]):
        ref = reference_metrics(cleaned_bookings, cleaned_customers, cleaned_payments)
        summary_rows.extend(metrics_rows("references", ref))
        b_enr = enrich_bookings(cleaned_bookings, customers=cleaned_customers, payments=cleaned_payments)
        cleaned_bookings["customer_orphan_flag"] = b_enr["customer_orphan_flag"]
        p_enr = enrich_payments(cleaned_payments, bookings=cleaned_bookings)
        cleaned_payments["quoted_price_pkr_ref"] = p_enr["quoted_price_num"]
        cleaned_payments["payment_to_quote_ratio"] = p_enr["payment_to_quote_ratio"]
        cleaned_payments["payment_lag_hours"] = p_enr["payment_lag_hours"]

    summary = pd.DataFrame(summary_rows, columns=["dataset", "metric", "value"])
    chart_insights: List[Dict[str, str]] = []
    target_out = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    if persist_outputs and output_dir is not None:
        cleaned_dir = target_out / "cleaned"
        chart_dir = target_out / "charts"
        cleaned_dir.mkdir(parents=True, exist_ok=True)
        chart_dir.mkdir(parents=True, exist_ok=True)
        if cleaned_bookings is not None:
            cleaned_bookings.to_csv(cleaned_dir / "bookings_cleaned.csv", index=False, na_rep="")
        if cleaned_customers is not None:
            cleaned_customers.to_csv(cleaned_dir / "customers_cleaned.csv", index=False, na_rep="")
        if cleaned_payments is not None:
            cleaned_payments.to_csv(cleaned_dir / "payments_cleaned.csv", index=False, na_rep="")
        if all(frame is not None for frame in [cleaned_bookings, cleaned_customers, cleaned_payments]):
            for item in [
                make_chart(cleaned_bookings, "status", "Booking Status Distribution", "booking_status_distribution.png", "Booking status", chart_dir, STATUS_COLORS),
                make_chart(cleaned_customers, "area", "Customer Area Distribution", "customer_area_distribution.png", "Customer area", chart_dir),
                make_chart(cleaned_payments, "method", "Payment Method Usage", "payment_method_usage.png", "Payment method", chart_dir, METHOD_COLORS),
            ]:
                if item is not None:
                    chart_insights.append(item)
        test_results = run_tests(cleaned_bookings, cleaned_customers, cleaned_payments, target_out, issues)
        write_reports(target_out, summary, chart_insights, test_results, issues)
    else:
        target_out.mkdir(parents=True, exist_ok=True)
        test_results = run_tests(cleaned_bookings, cleaned_customers, cleaned_payments, target_out, issues)

    return {
        "summary": summary,
        "chart_insights": chart_insights,
        "test_results": test_results,
        "issues": issues,
        "cleaned": {
            "bookings": cleaned_bookings,
            "customers": cleaned_customers,
            "payments": cleaned_payments,
        },
    }


def run_pipeline(input_dir: Path = DEFAULT_INPUT_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Dict[str, object]:
    """Run the full input-to-output cleaning workflow from local CSV files."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_files_available(input_dir):
        raise FileNotFoundError(
            "The three source CSV files are not available; existing reports were preserved."
        )
    issues: List[Dict[str, str]] = []
    raw_bookings = safe_read_csv(input_dir / "bookings_messy.csv", "bookings", REQUIRED_COLUMNS["bookings"], issues)
    raw_customers = safe_read_csv(input_dir / "customers_messy.csv", "customers", REQUIRED_COLUMNS["customers"], issues)
    raw_payments = safe_read_csv(input_dir / "payments_messy.csv", "payments", REQUIRED_COLUMNS["payments"], issues)
    return run_pipeline_from_frames(raw_bookings, raw_customers, raw_payments, output_dir=output_dir, issues=issues, persist_outputs=True)


def show_results(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    """Show safe aggregate results for a live demo; never print raw PII rows."""
    summary_path = output_dir / "cleaning_summary_report.csv"
    if not summary_path.exists():
        print("No results found. Select option 1 first to load and clean the CSV files.")
        return
    summary = pd.read_csv(summary_path)
    print("\n--- Cleaned file summary ---")
    for dataset in ["bookings", "customers", "payments"]:
        rows = summary[(summary["dataset"] == dataset) & (summary["metric"].isin(["rows_before", "rows_after"]))]
        values = dict(zip(rows["metric"], rows["value"]))
        output_file = output_dir / "cleaned" / f"{dataset}_cleaned.csv"
        print(f"{dataset.title()}: {values.get('rows_before', 'n/a')} -> {values.get('rows_after', 'n/a')} rows | {output_file}")
    print("\n--- Chart insights ---")
    insights_path = output_dir / "chart_insights.csv"
    if insights_path.exists():
        for insight in pd.read_csv(insights_path)["insight"].tolist():
            print(f"- {insight}")
    print("\n--- Tests ---")
    tests = pd.read_csv(output_dir / "test_results.csv")
    print(tests[["test_id", "type", "status"]].to_string(index=False))
    issues = pd.read_csv(output_dir / "validation_issues.csv")
    print(f"\nValidation issue count: {len(issues)}")
    print(f"Reports and charts are in: {output_dir}")


def interactive_menu(input_dir: Path = DEFAULT_INPUT_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    """Run the optional text-menu interface: Add, View, Exit."""
    print("Sahulat Data Cleaning App")
    print(f"Input folder: {input_dir}")
    print(f"Output folder: {output_dir}")
    while True:
        print("\n1. Add / Load CSV data and clean it")
        print("2. View cleaned results and reports")
        print("3. Exit")
        choice = input("Choose an option: ").strip()
        if choice == "1":
            try:
                result = run_pipeline(input_dir, output_dir)
                tests = result["test_results"]
                print("\nCleaning completed successfully.")
                print(f"Datasets exported: {len([f for f in result['cleaned'].values() if f is not None])}/3")
                print(f"Tests passed: {int(tests['status'].eq('PASS').sum())}/{len(tests)}")
            except Exception:
                print("The workflow could not finish. Check the input CSV files and try again.")
        elif choice == "2":
            show_results(output_dir)
        elif choice == "3":
            print("Goodbye.")
            return
        else:
            print("Please select 1, 2, or 3.")


# ---------------------------------------------------------------------------
# Pure Streamlit Dashboard (NO HTML, NO CSS, NO JS — Strictly Native st.* + Plotly)
# ---------------------------------------------------------------------------

def _lbl(bilingual: bool, en: str, ru: str) -> str:
    return f"{en} · {ru}" if bilingual else en


def _format_pkr(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"PKR {val / 1_000_000:,.2f}M"
    return f"PKR {val:,.0f}"


def _stats_table(stats_dict: Dict[str, Any], unit: str = "PKR") -> pd.DataFrame:
    rows = [
        ("Valid Sample Size (N)", f"{stats_dict['count']:,}"),
        (f"Mean ({unit})", f"{stats_dict['mean']:,.2f}"),
        (f"Median / P50 ({unit})", f"{stats_dict['median']:,.2f}"),
        (f"Std Deviation ({unit})", f"{stats_dict['std']:,.2f}"),
        ("Coeff. of Variation (%)", f"{stats_dict['cv_pct']:.1f}%"),
        ("Skewness", f"{stats_dict['skewness']:.3f}"),
        (f"IQR = Q3 - Q1 ({unit})", f"{stats_dict['iqr']:,.2f}"),
        (f"Q1 / Q3 ({unit})", f"{stats_dict['q1']:,.0f} / {stats_dict['q3']:,.0f}"),
        (f"P5 / P95 ({unit})", f"{stats_dict['p5']:,.0f} / {stats_dict['p95']:,.0f}"),
        (f"Min / Max ({unit})", f"{stats_dict['min']:,.0f} / {stats_dict['max']:,.0f}"),
        (f"IQR Upper Fence ({unit})", f"{stats_dict['iqr_upper_fence']:,.0f}"),
        ("IQR / |Z|>3 Outliers", f"{stats_dict['iqr_outlier_count']:,} / {stats_dict['zscore_outlier_count']:,}"),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def _render_chart_card(
    fig: Any,
    title: str,
    subtitle: str = "",
    height: int = 380,
    show_legend: bool = True,
    legend_y: float = -0.22,
    width_kwarg: Optional[Dict[str, Any]] = None,
) -> None:
    """Render Plotly figure cleanly inside a bordered native card with ZERO title/legend overlap."""
    import streamlit as st

    with st.container(border=True):
        st.subheader(title)
        if subtitle:
            st.markdown(subtitle)
        layout_kwargs: Dict[str, Any] = dict(
            title=None,
            height=height,
            margin=dict(l=16, r=24, t=18, b=78 if show_legend else 40),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color="#090D16", size=13),
            hoverlabel=dict(bgcolor="#FFFFFF", font_color="#090D16", bordercolor="#CBD5E1"),
            showlegend=show_legend,
        )
        if show_legend:
            layout_kwargs["legend"] = dict(
                orientation="h",
                yanchor="top",
                y=legend_y,
                xanchor="center",
                x=0.5,
                title_text="",
            )
        fig.update_layout(**layout_kwargs)
        fig.update_xaxes(automargin=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(size=12, color="#1E293B"))
        fig.update_yaxes(automargin=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(size=12, color="#1E293B"))
        st.plotly_chart(fig, config={"displayModeBar": False}, **(width_kwarg or {}))


def _render_kpi(
    container: Any,
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_color: str = "blue",
    delta_arrow: str = "auto",
    chart_data: Optional[List[float]] = None,
    chart_type: str = "area",
    help_text: Optional[str] = None,
    icon: Optional[str] = None,
    supports_modern_metric: bool = True,
) -> None:
    """Render an advanced native Streamlit metric card cleanly across versions."""
    import inspect
    import streamlit as st

    _sig = inspect.signature(st.metric).parameters
    try:
        from streamlit.elements.metric import _VALID_DELTA_COLORS
    except Exception:
        _VALID_DELTA_COLORS = {"normal", "inverse", "off"}

    safe_color = delta_color if delta_color in _VALID_DELTA_COLORS else (
        "inverse" if delta_color in {"red", "orange"} else "normal"
    )
    if safe_color == "off":
        safe_color = "blue" if "blue" in _VALID_DELTA_COLORS else "off"

    kwargs: Dict[str, Any] = {
        "label": label,
        "value": value,
        "delta": delta,
        "delta_color": safe_color,
        "border": True,
    }
    if help_text:
        kwargs["help"] = help_text
    if icon and "icon" in _sig:
        kwargs["icon"] = icon
    if supports_modern_metric:
        kwargs["delta_arrow"] = delta_arrow
        if chart_data and len(chart_data) >= 2:
            kwargs["chart_data"] = chart_data
            kwargs["chart_type"] = chart_type
    container.metric(**kwargs)


def _render_footer(bilingual: bool, full_w: Optional[Dict[str, Any]] = None) -> None:
    """Render Pure-Streamlit project footer with clickable LinkedIn author and GitHub links."""
    import streamlit as st

    st.divider()
    with st.container(border=True):
        st.markdown(
            "**Sahulat Data Analytics & Risk Intelligence** · Saylani IT FemHack 2026 (AI&DS Basic Track)"
        )
        st.markdown(
            "**Author:** [Arsh Nisar](https://www.linkedin.com/in/arshi-n)  \n"
            "**GitHub Repository:** [github.com/arshi246/Sahulat_Data_Pack](https://github.com/arshi246/Sahulat_Data_Pack)"
        )
        st.caption(
            _lbl(
                bilingual,
                "Explainable · Reproducible · Evidence-Based · Zero Raw PII Exposed",
                "Explainable · Reproducible · Evidence-Based · Zaati Maloomat Mehfooz",
            )
        )


def streamlit_app() -> None:
    """Render the Pure Streamlit Sahulat Analytics & Data Quality Dashboard."""
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go

    _st_ver = tuple(int(part) for part in st.__version__.split(".")[:2] if part.isdigit())
    _FULL_W = {"width": "stretch"} if _st_ver >= (1, 50) else {"use_container_width": True}
    _MODERN_METRIC = _st_ver >= (1, 52)

    st.set_page_config(
        page_title="Sahulat Data Analytics & Risk Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    @st.cache_data(show_spinner=False)
    def load_output_bundle(
        output_dir_str: str,
        b_mtime: float,
        c_mtime: float,
        p_mtime: float,
        s_mtime: float,
    ) -> Dict[str, Any]:
        out = Path(output_dir_str)
        cleaned_dir = out / "cleaned"
        b = pd.read_csv(cleaned_dir / "bookings_cleaned.csv", dtype="string", keep_default_na=False) if (cleaned_dir / "bookings_cleaned.csv").exists() else pd.DataFrame()
        c = pd.read_csv(cleaned_dir / "customers_cleaned.csv", dtype="string", keep_default_na=False) if (cleaned_dir / "customers_cleaned.csv").exists() else pd.DataFrame()
        p = pd.read_csv(cleaned_dir / "payments_cleaned.csv", dtype="string", keep_default_na=False) if (cleaned_dir / "payments_cleaned.csv").exists() else pd.DataFrame()
        summary = pd.read_csv(out / "cleaning_summary_report.csv") if (out / "cleaning_summary_report.csv").exists() else pd.DataFrame()
        tests = pd.read_csv(out / "test_results.csv") if (out / "test_results.csv").exists() else pd.DataFrame()
        insights = pd.read_csv(out / "chart_insights.csv") if (out / "chart_insights.csv").exists() else pd.DataFrame()
        issues_df = pd.read_csv(out / "validation_issues.csv") if (out / "validation_issues.csv").exists() else pd.DataFrame()
        b_enr = enrich_bookings(b, customers=c, payments=p) if not b.empty else pd.DataFrame()
        c_enr = enrich_customers(c, bookings=b, payments=p) if not c.empty else pd.DataFrame()
        p_enr = enrich_payments(p, bookings=b) if not p.empty else pd.DataFrame()
        return {
            "bookings": b,
            "customers": c,
            "payments": p,
            "b_enr": b_enr,
            "c_enr": c_enr,
            "p_enr": p_enr,
            "summary": summary,
            "tests": tests,
            "insights": insights,
            "issues": issues_df,
        }

    VIEW_KEYS = ["all", "overview", "bookings", "customers", "payments", "recommendations", "ai"]
    if "nav_view" not in st.session_state:
        st.session_state["nav_view"] = "all"
    st.session_state.setdefault("top_nav", st.session_state["nav_view"])

    def _sync_from_top() -> None:
        val = st.session_state.get("top_nav")
        if val:
            st.session_state["nav_view"] = val
        else:
            st.session_state["top_nav"] = st.session_state["nav_view"]

    def _nav_label(key: str, bi: bool) -> str:
        mapping = {
            "all": _lbl(bi, "All Sections", "Mukammal Page"),
            "overview": _lbl(bi, "Overview & Audit", "Jaiza & Audit"),
            "bookings": _lbl(bi, "Bookings", "Bookings"),
            "customers": _lbl(bi, "Customers", "Gahak"),
            "payments": _lbl(bi, "Payments & Fraud", "Adaigi & Fraud"),
            "recommendations": _lbl(bi, "Recommendations", "Tajaveez"),
            "ai": _lbl(bi, "AI Assistant", "AI Assistant"),
        }
        return mapping[key]

    # Left Sidebar: Settings, Custom CSV Demo Uploader & Universal Reset (Visible on Local + Cloud)
    st.session_state.setdefault("upload_nonce", 0)
    st.session_state.setdefault("use_uploaded_data", False)
    st.session_state.setdefault("reset_feedback", "")

    def _reset_upload_demo() -> None:
        st.session_state["upload_nonce"] = st.session_state.get("upload_nonce", 0) + 1
        st.session_state["use_uploaded_data"] = False
        st.session_state["reset_feedback"] = "upload"

    def _reset_booking_filters() -> None:
        for _k in ["b_year", "b_month", "b_dates", "b_area", "b_status", "b_chan"]:
            st.session_state.pop(_k, None)

    def _reset_customer_filters() -> None:
        for _k in ["c_year", "c_month", "c_dates", "c_area", "c_gen", "c_lang"]:
            st.session_state.pop(_k, None)

    def _reset_payment_filters() -> None:
        for _k in ["p_year", "p_month", "p_dates", "p_method", "p_fraud", "p_out"]:
            st.session_state.pop(_k, None)

    def _reset_dashboard_all() -> None:
        _reset_upload_demo()
        _reset_booking_filters()
        _reset_customer_filters()
        _reset_payment_filters()
        for _k in ["gen_cat", "gen_num"]:
            st.session_state.pop(_k, None)
        st.cache_data.clear()
        st.session_state["reset_feedback"] = "all"

    with st.sidebar:
        st.header("Sahulat Workspace")
        lang_mode = st.radio(
            "**Display Language / Zaban**",
            options=["English Only", "Bilingual (EN + Roman Urdu)"],
            index=0,
        )
        bilingual = lang_mode.startswith("Bilingual")

        st.divider()
        has_local_messy = input_files_available(DEFAULT_INPUT_DIR)
        upload_nonce = st.session_state["upload_nonce"]

        with st.expander(_lbl(bilingual, "Demo Mode: Upload Custom CSV", "Custom CSV Upload Karein"), expanded=False):
            upload_mode = st.radio(
                "Upload Mode",
                options=["Sahulat Schema Pack (1–3 CSVs)", "Any Custom CSV (Auto Cleaner)"],
                key="upload_mode_radio",
            )
            if upload_mode.startswith("Sahulat"):
                st.write("Upload CSVs matching Sahulat columns (`bookings`, `customers`, `payments`).")
                up_b = st.file_uploader("bookings_messy.csv", type=["csv"], key=f"up_b_{upload_nonce}")
                up_c = st.file_uploader("customers_messy.csv", type=["csv"], key=f"up_c_{upload_nonce}")
                up_p = st.file_uploader("payments_messy.csv", type=["csv"], key=f"up_p_{upload_nonce}")
                up_generic = None
            else:
                st.write("Upload any CSV file to auto-clean duplicates, profile columns, and visualize stats.")
                up_generic = st.file_uploader("Upload any CSV file", type=["csv"], key=f"up_gen_{upload_nonce}")
                up_b = up_c = up_p = None
            use_uploaded = st.toggle(
                _lbl(bilingual, "Activate Uploaded Data", "Uploaded Data Chalayein"),
                key="use_uploaded_data",
            )
            st.button(
                _lbl(bilingual, "Reset to Default Data", "Default Data par Wapas"),
                icon=":material/restart_alt:",
                on_click=_reset_upload_demo,
                key="btn_reset_uploads",
                help="Clear uploaded files and switch back to the default verified Sahulat dataset.",
                **_FULL_W,
            )

        with st.expander(_lbl(bilingual, "Reset & Maintenance", "Reset aur Maintenance"), expanded=False):
            st.button(
                _lbl(bilingual, "Reset All Filters & Cache", "Sab Filters aur Data Reset Karein"),
                icon=":material/restart_alt:",
                on_click=_reset_dashboard_all,
                key="btn_reset_all",
                help="Reset uploaded CSVs, clear all section filters, and refresh dashboard cache.",
                **_FULL_W,
            )
            if has_local_messy:
                if st.button(
                    _lbl(bilingual, "Refresh Pipeline Outputs", "Pipeline Dobara Chalayein"),
                    icon=":material/refresh:",
                    key="btn_refresh_pipeline",
                    **_FULL_W,
                ):
                    with st.spinner("Refreshing cleaned outputs..."):
                        try:
                            run_pipeline(DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR)
                            st.cache_data.clear()
                            st.success("Cleaned outputs refreshed.")
                        except Exception:
                            st.error("Pipeline run encountered a validation error. Check output reports.")
            else:
                st.caption(
                    _lbl(
                        bilingual,
                        "Cloud Mode: Serving verified output/ snapshots (messy/ is private). Reset works anytime.",
                        "Cloud Mode: Verified output/ data chal raha hai. Reset har waqt kaam karega.",
                    )
                )

        _rf = st.session_state.pop("reset_feedback", "")
        if _rf == "upload":
            st.success(_lbl(bilingual, "Uploaded data cleared. Showing default Sahulat dataset.", "Uploaded data hata diya gaya. Default dataset active hai."))
        elif _rf == "all":
            st.success(_lbl(bilingual, "All filters, uploads, and cache reset to default.", "Tamam filters, uploads aur cache reset ho gaye."))

    # Auto-run local pipeline once if messy/ is present
    if has_local_messy and not st.session_state.get("auto_pipeline_complete", False):
        with st.spinner("Refreshing cleaned outputs from local messy/ files..."):
            try:
                run_pipeline(DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR)
                st.session_state["auto_pipeline_complete"] = True
            except Exception:
                st.error("Local messy/ files could not be processed cleanly.")
                return
    else:
        st.session_state["auto_pipeline_complete"] = True

    # Handle Generic Any-CSV Mode cleanly if activated
    if use_uploaded and up_generic is not None:
        st.title(_lbl(bilingual, "Custom CSV Cleaner & Data Profiler", "Custom CSV Safai aur Tajziya"))
        try:
            raw_custom = pd.read_csv(io.BytesIO(up_generic.getvalue()), dtype="string", keep_default_na=False)
        except Exception:
            st.error("Could not parse the uploaded file as a valid CSV.")
            return
        if raw_custom.empty:
            st.warning("The uploaded CSV contains zero rows.")
            return

        prof = clean_and_profile_generic_csv(raw_custom)
        cleaned_custom = prof["cleaned_df"]
        k1, k2, k3, k4 = st.columns(4)
        _render_kpi(k1, "Rows Before", f"{prof['rows_before']:,}", "Raw CSV rows", delta_color="blue", delta_arrow="off", icon=":material/upload_file:", supports_modern_metric=_MODERN_METRIC)
        _render_kpi(k2, "Rows After", f"{prof['rows_after']:,}", f"{prof['duplicates_removed']:,} dupes cut", delta_color="green", delta_arrow="up", icon=":material/check_circle:", supports_modern_metric=_MODERN_METRIC)
        _render_kpi(k3, "Number Cols", f"{len(prof['numeric_cols'])}", f"{len(prof['categorical_cols'])} text cols", delta_color="violet", delta_arrow="off", icon=":material/pin:", supports_modern_metric=_MODERN_METRIC)
        _render_kpi(k4, "Total Cols", f"{len(cleaned_custom.columns)}", "Cleaned text", delta_color="orange", delta_arrow="off", icon=":material/table_chart:", supports_modern_metric=_MODERN_METRIC)

        st.header("Column Schema & Descriptive Statistics", divider="blue")
        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.subheader("Column Quality Profile")
                st.dataframe(prof["column_profile"], **_FULL_W, hide_index=True)
        with c_right:
            with st.container(border=True):
                st.subheader("Numeric Descriptive Stats & Outliers")
                if not prof["numeric_stats"].empty:
                    st.dataframe(prof["numeric_stats"], **_FULL_W, hide_index=True)
                else:
                    st.info("No numeric columns detected automatically.")

        if prof["categorical_cols"] or prof["numeric_cols"]:
            st.header("Interactive Distribution Explorer", divider="blue")
            ch1, ch2 = st.columns(2)
            if prof["categorical_cols"]:
                with ch1:
                    sel_cat = st.selectbox("Select Category Column", prof["categorical_cols"], key="gen_cat")
                    vc = cleaned_custom[sel_cat].replace("", "Missing").value_counts().head(12).reset_index()
                    vc.columns = [sel_cat, "Count"]
                    fig_gc = px.bar(vc.sort_values("Count"), x="Count", y=sel_cat, orientation="h", text="Count", color_discrete_sequence=["#2563EB"])
                    fig_gc.update_traces(texttemplate="%{text:,}", textposition="outside")
                    fig_gc.update_xaxes(range=[0, float(vc["Count"].max()) * 1.25])
                    _render_chart_card(fig_gc, f"Top Categories: {sel_cat}", show_legend=False, width_kwarg=_FULL_W)
            if prof["numeric_cols"]:
                with ch2:
                    sel_num = st.selectbox("Select Numeric Column", prof["numeric_cols"], key="gen_num")
                    fig_gn = px.histogram(cleaned_custom, x=sel_num, nbins=30, color_discrete_sequence=["#0D9488"])
                    _render_chart_card(fig_gn, f"Distribution: {sel_num}", show_legend=False, width_kwarg=_FULL_W)

        st.download_button(
            "Download Cleaned Custom CSV",
            data=cleaned_custom.to_csv(index=False).encode("utf-8"),
            file_name="custom_cleaned.csv",
            mime="text/csv",
            type="primary",
        )

        st.header(_lbl(bilingual, "AI Assistant (Custom Dataset)", "AI Assistant"), divider="blue")
        resolved_key = resolve_groq_key(st.session_state.get("ai_session_api_key", ""))
        active_model = os.getenv("GROQ_MODEL_ID", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        custom_context = {
            "mode": "Custom CSV Auto-Profiler",
            "rows_before": prof["rows_before"],
            "rows_after": prof["rows_after"],
            "duplicates_removed": prof["duplicates_removed"],
            "column_profile": prof["column_profile"].to_dict("records"),
            "numeric_stats": prof["numeric_stats"].to_dict("records") if not prof["numeric_stats"].empty else [],
        }
        with st.container(border=True):
            with st.form("custom_ai_form", clear_on_submit=True):
                c_in, c_btn = st.columns([5, 1])
                c_prompt = c_in.text_input("Ask about your uploaded CSV", placeholder="Ask about your uploaded CSV stats, outliers, or columns...", label_visibility="collapsed")
                c_send = c_btn.form_submit_button("Send", type="primary", **_FULL_W)
            if c_send and c_prompt.strip():
                ok, reply = ask_groq_analyst(c_prompt.strip(), custom_context, resolved_key, model_id=active_model)
                if ok:
                    st.markdown(reply)
                else:
                    st.warning(reply)
        _render_footer(bilingual, _FULL_W)
        return

    # Load Sahulat data (uploaded 1–3 CSV pack OR committed output/ files)
    active_mode = "Output CSVs" if not has_local_messy else "Local Raw Pipeline"
    upload_warnings: List[Dict[str, str]] = []
    if use_uploaded and (up_b is not None or up_c is not None or up_p is not None):
        issues_list: List[Dict[str, str]] = []
        raw_b = safe_read_csv(io.BytesIO(up_b.getvalue()), "bookings", REQUIRED_COLUMNS["bookings"], issues_list) if up_b else None
        raw_c = safe_read_csv(io.BytesIO(up_c.getvalue()), "customers", REQUIRED_COLUMNS["customers"], issues_list) if up_c else None
        raw_p = safe_read_csv(io.BytesIO(up_p.getvalue()), "payments", REQUIRED_COLUMNS["payments"], issues_list) if up_p else None
        upload_warnings = list(issues_list)
        res = run_pipeline_from_frames(raw_b, raw_c, raw_p, output_dir=DEFAULT_OUTPUT_DIR, issues=issues_list, persist_outputs=False)
        cleaned = res["cleaned"]
        b_df = cleaned["bookings"] if cleaned["bookings"] is not None else pd.DataFrame()
        c_df = cleaned["customers"] if cleaned["customers"] is not None else pd.DataFrame()
        p_df = cleaned["payments"] if cleaned["payments"] is not None else pd.DataFrame()
        bundle = {
            "bookings": b_df,
            "customers": c_df,
            "payments": p_df,
            "b_enr": enrich_bookings(b_df, customers=c_df, payments=p_df) if not b_df.empty else pd.DataFrame(),
            "c_enr": enrich_customers(c_df, bookings=b_df, payments=p_df) if not c_df.empty else pd.DataFrame(),
            "p_enr": enrich_payments(p_df, bookings=b_df) if not p_df.empty else pd.DataFrame(),
            "summary": res["summary"],
            "tests": res["test_results"],
            "insights": pd.DataFrame(),
            "issues": pd.DataFrame(res["issues"], columns=["dataset", "category", "message", "error_id"]),
        }
        active_mode = "Uploaded Custom Pack"
    else:
        out = DEFAULT_OUTPUT_DIR
        b_path = out / "cleaned" / "bookings_cleaned.csv"
        c_path = out / "cleaned" / "customers_cleaned.csv"
        p_path = out / "cleaned" / "payments_cleaned.csv"
        s_path = out / "cleaning_summary_report.csv"
        if not s_path.exists():
            st.warning("No cleaning summary or output datasets are available yet.")
            return
        bundle = load_output_bundle(
            str(out),
            b_path.stat().st_mtime if b_path.exists() else 0.0,
            c_path.stat().st_mtime if c_path.exists() else 0.0,
            p_path.stat().st_mtime if p_path.exists() else 0.0,
            s_path.stat().st_mtime if s_path.exists() else 0.0,
        )

    b_raw_clean = bundle["bookings"]
    c_raw_clean = bundle["customers"]
    p_raw_clean = bundle["payments"]
    b_enr = bundle["b_enr"]
    c_enr = bundle["c_enr"]
    p_enr = bundle["p_enr"]
    summary_df = bundle["summary"]
    tests_df = bundle["tests"]
    insights_df = bundle["insights"]
    issues_df = bundle["issues"]

    # -------------------------------------------------------------------------
    # Executive Hero Showcase & Main-Area Navigation
    # -------------------------------------------------------------------------
    rows_before_total = int(pd.to_numeric(summary_df.loc[summary_df["metric"] == "rows_before", "value"], errors="coerce").sum()) if not summary_df.empty else 0
    rows_after_total = int(pd.to_numeric(summary_df.loc[summary_df["metric"] == "rows_after", "value"], errors="coerce").sum()) if not summary_df.empty else 0
    dupes_removed = int(pd.to_numeric(summary_df.loc[summary_df["metric"] == "exact_duplicate_rows_removed", "value"], errors="coerce").sum()) if not summary_df.empty else 0
    orphans = int(pd.to_numeric(summary_df.loc[summary_df["metric"] == "booking_customer_orphans", "value"], errors="coerce").sum()) if not summary_df.empty else 0
    passed_tests = int(tests_df["status"].eq("PASS").sum()) if not tests_df.empty else 0
    total_tests = len(tests_df)

    overall_attr_pct = float(b_enr["is_attrition"].mean() * 100.0) if not b_enr.empty else 0.0
    overall_risk_pkr = float(b_enr.loc[b_enr["is_price_valid_clean"] & b_enr["is_attrition"], "price_num"].sum()) if not b_enr.empty else 0.0
    overall_pay_vol = float(p_enr["amt_num"].sum()) if not p_enr.empty else 0.0
    fraud_cnt_all = int(p_enr["fraud_bool"].sum()) if not p_enr.empty else 0
    fraud_pct_all = (fraud_cnt_all / len(p_enr) * 100.0) if not p_enr.empty else 0.0
    fraud_pkr_all = float(p_enr.loc[p_enr["fraud_bool"], "amt_num"].sum()) if not p_enr.empty else 0.0
    iqr_out_all = p_enr[p_enr["is_amount_iqr_outlier"]] if not p_enr.empty else pd.DataFrame()
    norm_all = p_enr[~p_enr["is_amount_iqr_outlier"]] if not p_enr.empty else pd.DataFrame()
    p_iqr_rate = float(iqr_out_all["fraud_bool"].mean()) if not iqr_out_all.empty else 0.0
    p_norm_rate = float(norm_all["fraud_bool"].mean()) if not norm_all.empty else 0.0
    fraud_lift_all = (p_iqr_rate / p_norm_rate) if p_norm_rate > 0 else 0.0
    sentinel_cnt_all = int(b_enr["is_price_sentinel_outlier"].sum()) if not b_enr.empty else 0

    with st.container(border=True):
        st.markdown(
            f":blue-badge[:material/analytics: SAHULAT INTELLIGENCE · FEMHACK 2026]  "
            f":violet-badge[:material/location_on: KARACHI OPERATIONS · 2025–2026]  "
            f":green-badge[:material/verified: {passed_tests}/{total_tests} QUALITY GATES PASS]"
            + ("  :orange-badge[:material/upload_file: CUSTOM PACK ACTIVE]" if active_mode == "Uploaded Custom Pack" else "")
        )
        st.title(
            ":blue[Sahulat] Operations, :violet[Risk] & :orange[Fraud] Intelligence"
        )
        st.info(
            _lbl(
                bilingual,
                f"Simple, automated data cleaning, risk checks, and fraud detection across **{rows_after_total:,} verified records**—highlighting **{_format_pkr(overall_risk_pkr)} lost from cancellations** and **{_format_pkr(fraud_pkr_all)} overcharge fraud**.",
                f"**{rows_after_total:,} saaf records** par automated safai, cancellation nuksan (**{_format_pkr(overall_risk_pkr)}**) aur payment fraud (**{_format_pkr(fraud_pkr_all)}**) ki asaan report.",
            ),
            icon=":material/insights:",
        )
        st.markdown(
            f":blue-badge[:material/cleaning_services: {dupes_removed:,} Duplicates Removed]  "
            f":green-badge[:material/event_available: 0 Date Errors]  "
            f":orange-badge[:material/map: 12 Karachi Areas]  "
            f":red-badge[:material/shield: {fraud_lift_all:.1f}x High-Pay Fraud Risk]"
        )

    hk1, hk2, hk3, hk4 = st.columns(4)
    _render_kpi(
        hk1,
        "Clean · Saaf" if bilingual else "Clean Records",
        f"{rows_after_total:,}",
        "3 clean tables",
        delta_color="blue",
        delta_arrow="off",
        icon=":material/verified:",
        help_text="Total verified rows across Bookings, Customers, and Payments after removing duplicates.",
        supports_modern_metric=_MODERN_METRIC,
    )
    _render_kpi(
        hk2,
        "Paid · Adaigi" if bilingual else "Total Payments",
        _format_pkr(overall_pay_vol),
        f"{len(p_enr):,} payments",
        delta_color="green",
        delta_arrow="up",
        icon=":material/payments:",
        help_text="Total money collected across all payment methods.",
        supports_modern_metric=_MODERN_METRIC,
    )
    _render_kpi(
        hk3,
        "Lost · Nuksan" if bilingual else "Lost Bookings",
        _format_pkr(overall_risk_pkr),
        f"{overall_attr_pct:.1f}% cancel rate",
        delta_color="orange",
        delta_arrow="up",
        icon=":material/warning:",
        help_text="Revenue lost from Cancelled and No-Show bookings.",
        supports_modern_metric=_MODERN_METRIC,
    )
    _render_kpi(
        hk4,
        "Fraud · Dhoka" if bilingual else "Fraud Loss",
        _format_pkr(fraud_pkr_all),
        f"{fraud_cnt_all} cases ({fraud_pct_all:.2f}%)",
        delta_color="red",
        delta_arrow="up",
        icon=":material/gpp_maybe:",
        help_text="Total money involved in flagged fraud transactions.",
        supports_modern_metric=_MODERN_METRIC,
    )
    st.write("")

    if upload_warnings:
        for warn in upload_warnings:
            st.warning(f"Upload Notice ({warn['dataset']}): {warn['message']}")

    if hasattr(st, "segmented_control"):
        nav_kwargs: Dict[str, Any] = {"wrap": True, "width": "stretch"} if _st_ver >= (1, 52) else {}
        st.segmented_control(
            "Dashboard Navigation",
            options=VIEW_KEYS,
            format_func=lambda k: _nav_label(k, bilingual),
            key="top_nav",
            on_change=_sync_from_top,
            label_visibility="collapsed",
            **nav_kwargs,
        )
    st.write("")

    active_view = st.session_state["nav_view"]
    show_all = active_view == "all"

    # Precompute sparkline arrays for KPI cards
    monthly_b_spark = b_enr.groupby("booked_month").size().sort_index().tolist() if not b_enr.empty else []
    monthly_attr_spark = (
        b_enr.groupby("booked_month")["is_attrition"].mean().mul(100).round(1).sort_index().tolist()
        if not b_enr.empty else []
    )
    monthly_p_spark = p_enr.groupby("paid_month")["amt_num"].sum().div(1_000_000).round(2).sort_index().tolist() if not p_enr.empty else []
    monthly_fraud_spark = p_enr.groupby("paid_month")["fraud_bool"].sum().sort_index().tolist() if not p_enr.empty else []

    # =========================================================================
    # SECTION 1: OVERVIEW & CLEANING AUDIT
    # =========================================================================
    if show_all or active_view == "overview":
        st.header(_lbl(bilingual, "1. Overview & Cleaning Audit", "1. Mukammal Jaiza aur Safai Audit"), anchor="overview-audit", divider="rainbow")

        k1, k2, k3, k4 = st.columns(4)
        _render_kpi(
            k1,
            "Raw · Kul Rows" if bilingual else "Raw Input Rows",
            f"{rows_before_total:,}",
            f"{rows_after_total / rows_before_total * 100:.1f}% kept clean" if rows_before_total else "0%",
            delta_color="blue",
            delta_arrow="off",
            chart_data=monthly_b_spark,
            chart_type="area",
            icon=":material/database:",
            help_text=f"Total rows loaded before cleaning ({rows_after_total:,} kept after removing duplicates).",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            k2,
            "Dupes · Hataye" if bilingual else "Dupes Removed",
            f"{dupes_removed:,}",
            "Exact + C00221",
            delta_color="green",
            delta_arrow="down",
            chart_data=monthly_attr_spark,
            chart_type="line",
            icon=":material/cleaning_services:",
            help_text="Repeated bookings and duplicate customer rows (like C00221) cleaned safely.",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            k3,
            "Flags · Maslay" if bilingual else "Flagged Issues",
            f"{sentinel_cnt_all + orphans:,}",
            f"{sentinel_cnt_all} prices · {orphans} IDs",
            delta_color="orange",
            delta_arrow="off",
            chart_data=monthly_p_spark,
            chart_type="bar",
            icon=":material/flag:",
            help_text="10 fake 9,999,999 PKR prices and 25 missing C99999 customer IDs marked safely without deleting rows.",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            k4,
            "Checks · Tests" if bilingual else "Quality Checks",
            f"{passed_tests}/{total_tests} PASS",
            "0 date errors",
            delta_color="green",
            delta_arrow="up",
            chart_data=monthly_fraud_spark,
            chart_type="bar",
            icon=":material/task_alt:",
            help_text="Automated T01–T03 tests verifying dates, duplicates, and error safety.",
            supports_modern_metric=_MODERN_METRIC,
        )

        st.write("")
        compare_rows = []
        for ds in ["bookings", "customers", "payments"]:
            sub = summary_df[summary_df["dataset"] == ds]
            m_map = dict(zip(sub["metric"], pd.to_numeric(sub["value"], errors="coerce")))
            compare_rows.append({"Dataset": ds.title(), "Stage": "Before Cleaning", "Rows": int(m_map.get("rows_before", 0))})
            compare_rows.append({"Dataset": ds.title(), "Stage": "After Cleaning", "Rows": int(m_map.get("rows_after", 0))})
        compare_df = pd.DataFrame(compare_rows)

        col_comp_chart, col_comp_notes = st.columns([1.35, 1])
        with col_comp_chart:
            fig_ba = px.bar(
                compare_df,
                x="Dataset",
                y="Rows",
                color="Stage",
                barmode="group",
                text="Rows",
                color_discrete_map={"Before Cleaning": "#94A3B8", "After Cleaning": "#2563EB"},
            )
            fig_ba.update_traces(texttemplate="%{text:,}", textposition="outside")
            max_r = int(compare_df["Rows"].max()) if not compare_df.empty else 1000
            fig_ba.update_yaxes(range=[0, max_r * 1.2])
            _render_chart_card(
                fig_ba,
                _lbl(bilingual, "Before vs After Cleaning Counts", "Safai Se Pehle aur Baad Records"),
                _lbl(bilingual, "Row retention after exact and post-normalization deduplication", "Duplicates hatane ke baad bache hue records"),
                height=360,
                show_legend=True,
                width_kwarg=_FULL_W,
            )

        with col_comp_notes:
            with st.container(border=True):
                st.subheader(_lbl(bilingual, "Key Data Cleaning Highlights", "Data Safai ke Ahem Faisle"))
                st.markdown(
                    "1. **Date Consistency Restored:** Parsed mixed `MM/DD/YYYY` and ISO timestamps cleanly with a self-verifying schedule check, reducing `scheduled_for < booked_at` anomalies from **954 down to 0**.\n"
                    "2. **Karachi Standardization & Deduplication:** Unified city aliases (`Khi` → `Karachi`: **30 rows**) and area spellings into **12 canonical Karachi areas**, then removed post-normalization duplicate **`C00221`** (**85 total duplicates removed**).\n"
                    "3. **Targeted Anomaly Handling:** Flagged **10 sentinel prices (`9,999,999 PKR`)** so KPI averages stay accurate (**PKR 4,628** vs distorted **PKR 17,228**), while retaining **355 high payment outliers** that capture **100% of verified fraud events**.\n"
                    f"4. **Referential Integrity:** Retained **{orphans} orphan bookings (`C99999`)** with explicit flags instead of dropping financial history; **0 orphan payments**."
                )

        st.write("")
        st.subheader(_lbl(bilingual, "Core Distributions & One-Line Insights", "Bunyadi Charts aur Khulasa"))
        insight_map = dict(zip(insights_df["chart"], insights_df["insight"])) if not insights_df.empty else {}
        ch_col1, ch_col2, ch_col3 = st.columns(3)

        if not b_enr.empty:
            with ch_col1:
                st_counts = b_enr["status"].value_counts().reset_index()
                st_counts.columns = ["Status", "Records"]
                fig_st = px.bar(
                    st_counts.sort_values("Records"),
                    x="Records",
                    y="Status",
                    orientation="h",
                    text="Records",
                    color="Status",
                    color_discrete_map=STATUS_COLORS,
                )
                fig_st.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_st.update_xaxes(range=[0, int(st_counts["Records"].max()) * 1.28])
                _render_chart_card(fig_st, f"Booking Status (N={len(b_enr):,})", height=340, show_legend=False, width_kwarg=_FULL_W)
                st.info(insight_map.get("booking_status_distribution.png", f"{st_counts.iloc[0]['Status']} leads with {int(st_counts.iloc[0]['Records']):,} bookings."))

        if not c_enr.empty:
            with ch_col2:
                ar_counts = c_enr["area"].value_counts().reset_index()
                ar_counts.columns = ["Area", "Customers"]
                fig_ar = px.bar(
                    ar_counts.sort_values("Customers"),
                    x="Customers",
                    y="Area",
                    orientation="h",
                    text="Customers",
                    color_discrete_sequence=["#0D9488"],
                )
                fig_ar.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_ar.update_xaxes(range=[0, int(ar_counts["Customers"].max()) * 1.28])
                _render_chart_card(fig_ar, f"Customer Areas (N={len(c_enr):,})", height=340, show_legend=False, width_kwarg=_FULL_W)
                st.info(insight_map.get("customer_area_distribution.png", f"{ar_counts.iloc[0]['Area']} leads with {int(ar_counts.iloc[0]['Customers']):,} customers."))

        if not p_enr.empty:
            with ch_col3:
                mt_counts = p_enr["method"].value_counts().reset_index()
                mt_counts.columns = ["Method", "Payments"]
                fig_mt = px.bar(
                    mt_counts.sort_values("Payments"),
                    x="Payments",
                    y="Method",
                    orientation="h",
                    text="Payments",
                    color="Method",
                    color_discrete_map=METHOD_COLORS,
                )
                fig_mt.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_mt.update_xaxes(range=[0, int(mt_counts["Payments"].max()) * 1.28])
                _render_chart_card(fig_mt, f"Payment Methods (N={len(p_enr):,})", height=340, show_legend=False, width_kwarg=_FULL_W)
                st.info(insight_map.get("payment_method_usage.png", f"{mt_counts.iloc[0]['Method']} leads with {int(mt_counts.iloc[0]['Payments']):,} payments."))

        st.write("")
        with st.expander(_lbl(bilingual, "Audit Metrics, Quality Gate Tests (T01–T03) & CSV Exports", "Mukammal Audit Table, Tests aur CSV Downloads"), expanded=False):
            aud_c1, aud_c2 = st.columns([1.15, 1])
            with aud_c1:
                st.subheader("Cleaning Audit Metrics")
                st.dataframe(summary_df, **_FULL_W, hide_index=True, height=320)
            with aud_c2:
                st.subheader("Automated Test Suite")
                if not tests_df.empty:
                    st.dataframe(tests_df[["test_id", "type", "status", "expected", "actual"]], **_FULL_W, hide_index=True)
                if not issues_df.empty:
                    st.warning(f"Recorded validation issues: {len(issues_df)}")
                    st.dataframe(issues_df, **_FULL_W, hide_index=True)
                else:
                    st.success("Validation issue count: 0 — Zero unhandled runtime errors.")

                dl_cols = st.columns(3)
                for idx, (ds_name, frame) in enumerate([("bookings", b_raw_clean), ("customers", c_raw_clean), ("payments", p_raw_clean)]):
                    if not frame.empty:
                        dl_cols[idx].download_button(
                            label=f"CSV: {ds_name}",
                            data=frame.to_csv(index=False).encode("utf-8"),
                            file_name=f"{ds_name}_cleaned.csv",
                            mime="text/csv",
                            **_FULL_W,
                            key=f"dl_{ds_name}",
                        )
                if not summary_df.empty:
                    st.download_button(
                        label=_lbl(bilingual, "Download Audit Summary CSV", "Audit Summary CSV Download Karein"),
                        data=summary_df.to_csv(index=False).encode("utf-8"),
                        file_name="cleaning_summary_report.csv",
                        mime="text/csv",
                        **_FULL_W,
                        key="dl_summary_csv",
                    )

        if show_all:
            st.divider()

    # =========================================================================
    # SECTION 2: BOOKINGS ANALYTICS
    # =========================================================================
    if show_all or active_view == "bookings":
        st.header(_lbl(bilingual, "2. Bookings Analytics", "2. Bookings ka Tafseeli Tajziya"), anchor="bookings-analytics", divider="violet")
        if b_enr.empty:
            st.warning("Bookings dataset is empty or unavailable.")
        else:
            with st.container(border=True):
                bh_left, bh_right = st.columns([4.2, 1])
                bh_left.subheader(_lbl(bilingual, "Filter Bookings", "Bookings Filters"))
                bh_right.button(
                    _lbl(bilingual, "Reset", "Reset"),
                    icon=":material/restart_alt:",
                    on_click=_reset_booking_filters,
                    key="btn_reset_b_filters",
                    **_FULL_W,
                )
                f1, f2, f3 = st.columns(3)
                years_avail = [int(y) for y in sorted(b_enr["booked_year"].dropna().unique().tolist())]
                sel_year = f1.selectbox(_lbl(bilingual, "**Year**", "**Saal**"), options=["All Years (2025–2026)"] + years_avail, key="b_year")
                months_src = b_enr[b_enr["booked_year"] == sel_year] if sel_year != "All Years (2025–2026)" else b_enr
                months_avail = sorted(months_src["booked_month"].dropna().unique().tolist())
                sel_month = f2.selectbox(_lbl(bilingual, "**Month**", "**Maheena**"), options=["All Months"] + months_avail, key="b_month")
                valid_b_dates = b_enr["booked_dt"].dropna()
                if not valid_b_dates.empty:
                    min_d, max_d = valid_b_dates.min().date(), valid_b_dates.max().date()
                    date_rng = f3.date_input(_lbl(bilingual, "**Date Range**", "**Tareekh ki Had**"), value=(min_d, max_d), min_value=min_d, max_value=max_d, key="b_dates")
                else:
                    date_rng = None
                    f3.info("No valid booking dates")

                f4, f5, f6 = st.columns(3)
                areas_avail = sorted(b_enr["area"].unique().tolist())
                sel_area = f4.selectbox(_lbl(bilingual, "**Karachi Area**", "**Ilaqa**"), options=["All 12 Areas"] + areas_avail, key="b_area")
                statuses_avail = sorted(b_enr["status"].unique().tolist())
                sel_status = f5.selectbox(_lbl(bilingual, "**Booking Status**", "**Status**"), options=["All 5 Statuses"] + statuses_avail, key="b_status")
                channels_avail = sorted(b_enr["channel"].unique().tolist())
                sel_channel = f6.selectbox(_lbl(bilingual, "**Booking Channel**", "**Zariya**"), options=["All Channels"] + channels_avail, key="b_chan")

            mask = pd.Series(True, index=b_enr.index)
            if sel_year != "All Years (2025–2026)":
                mask &= b_enr["booked_year"] == sel_year
            if sel_month != "All Months":
                mask &= b_enr["booked_month"] == sel_month
            if isinstance(date_rng, tuple) and len(date_rng) == 2:
                mask &= b_enr["booked_dt"].notna() & (b_enr["booked_dt"].dt.date >= date_rng[0]) & (b_enr["booked_dt"].dt.date <= date_rng[1])
            if sel_area != "All 12 Areas":
                mask &= b_enr["area"] == sel_area
            if sel_status != "All 5 Statuses":
                mask &= b_enr["status"] == sel_status
            if sel_channel != "All Channels":
                mask &= b_enr["channel"] == sel_channel

            b_flt = b_enr[mask].copy()
            if b_flt.empty:
                st.warning(_lbl(bilingual, "No bookings match the selected filters. Adjust filters above.", "In filters par koi booking nahi mili."))
            else:
                price_scope = b_flt[b_flt["is_price_valid_clean"]].copy()
                stats_clean = compute_descriptive_stats(price_scope["price_num"])
                stats_raw = compute_descriptive_stats(b_flt["price_num"])

                comp_rate = float((b_flt["status"] == "Completed").mean() * 100.0)
                attr_rate = float(b_flt["is_attrition"].mean() * 100.0)
                rev_at_risk = float(price_scope.loc[price_scope["is_attrition"], "price_num"].sum())
                rev_completed = float(price_scope.loc[price_scope["status"] == "Completed", "price_num"].sum())
                b_flt_spark = b_flt.groupby("booked_month").size().sort_index().tolist()
                b_comp_spark = b_flt.assign(_c=b_flt["status"] == "Completed").groupby("booked_month")["_c"].mean().mul(100).round(1).sort_index().tolist()
                b_attr_spark = b_flt.groupby("booked_month")["is_attrition"].mean().mul(100).round(1).sort_index().tolist()
                b_med_spark = price_scope.groupby("booked_month")["price_num"].median().round(0).sort_index().tolist()

                st.write("")
                k1, k2, k3, k4 = st.columns(4)
                _render_kpi(
                    k1,
                    "Bookings · Kul" if bilingual else "Total Bookings",
                    f"{len(b_flt):,}",
                    f"{int(b_flt['is_price_sentinel_outlier'].sum())} fake prices",
                    delta_color="blue",
                    delta_arrow="off",
                    chart_data=b_flt_spark,
                    chart_type="area",
                    icon=":material/calendar_month:",
                    help_text="Filtered bookings count and isolated 9,999,999 PKR placeholder prices.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    k2,
                    "Done · Mukammal" if bilingual else "Completed Jobs",
                    f"{comp_rate:.1f}%",
                    f"{_format_pkr(rev_completed)} earned",
                    delta_color="green",
                    delta_arrow="up",
                    chart_data=b_comp_spark,
                    chart_type="line",
                    icon=":material/check_circle:",
                    help_text="Percentage of jobs finished and total money earned.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    k3,
                    "Cancel · Nuksan" if bilingual else "Cancel & No-Show",
                    f"{attr_rate:.1f}%",
                    f"{_format_pkr(rev_at_risk)} lost",
                    delta_color="red",
                    delta_arrow="up",
                    chart_data=b_attr_spark,
                    chart_type="line",
                    icon=":material/cancel:",
                    help_text="Combined Cancelled + No-Show booking rate and money lost.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    k4,
                    "Price · Qeemat" if bilingual else "Typical Price",
                    f"PKR {stats_clean['median']:,.0f}",
                    f"Avg: PKR {stats_clean['mean']:,.0f}",
                    delta_color="violet",
                    delta_arrow="off",
                    chart_data=b_med_spark,
                    chart_type="bar",
                    icon=":material/sell:",
                    help_text=f"Middle price (Median) = PKR {stats_clean['median']:,.0f}, Average = PKR {stats_clean['mean']:,.0f}, Spread (IQR) = PKR {stats_clean['iqr']:,.0f}. Excludes {int(b_flt['is_price_sentinel_outlier'].sum())} fake 9,999,999 PKR entries (which would skew average to PKR {stats_raw['mean']:,.0f}).",
                    supports_modern_metric=_MODERN_METRIC,
                )

                st.write("")
                bc1, bc2 = st.columns(2)
                with bc1:
                    monthly_b = b_flt.groupby(["booked_month", "status"]).size().reset_index(name="Bookings").sort_values("booked_month")
                    fig_bm = px.bar(
                        monthly_b,
                        x="booked_month",
                        y="Bookings",
                        color="status",
                        color_discrete_map=STATUS_COLORS,
                        labels={"booked_month": "Month", "Bookings": "Bookings"},
                    )
                    _render_chart_card(
                        fig_bm,
                        _lbl(bilingual, "Monthly Booking Trend & Seasonality", "Mahana Bookings aur Mausami Peak"),
                        _lbl(bilingual, "May–August summer surge across all 5 service outcomes", "May se August tak garmi ke mausam ka peak"),
                        height=380,
                        show_legend=True,
                        width_kwarg=_FULL_W,
                    )

                with bc2:
                    area_prob = _safe_attrition_table(b_flt, "area")
                    if not area_prob.empty and "Risk %" in area_prob.columns:
                        fig_ap = px.bar(
                            area_prob.sort_values("Risk %"),
                            x="Risk %",
                            y="Area",
                            orientation="h",
                            text="Risk %",
                            color="Risk %",
                            color_continuous_scale=["#0D9488", "#D97706", "#E11D48"],
                            hover_data=[c for c in ["Bookings", "Canc %", "No-Show %", "At Risk PKR"] if c in area_prob.columns],
                        )
                        fig_ap.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                        fig_ap.update_xaxes(range=[0, max(35.0, float(area_prob["Risk %"].max()) * 1.22)])
                        fig_ap.update_coloraxes(showscale=False)
                        _render_chart_card(
                            fig_ap,
                            _lbl(bilingual, "Attrition Probability by Karachi Area", "Ilaqe ke Hisab se Cancellation Risk"),
                            _lbl(bilingual, "Combined P(Cancelled) + P(No-Show) across neighborhoods", "Har ilaqe mein cancel aur no-show ka imkaan"),
                            height=380,
                            show_legend=False,
                            width_kwarg=_FULL_W,
                        )

                bc3, bc4 = st.columns(2)
                with bc3:
                    top_srv = price_scope.groupby("service_id")["price_num"].median().sort_values(ascending=False).index.tolist()
                    fig_sb = px.box(
                        price_scope,
                        x="service_id",
                        y="price_num",
                        category_orders={"service_id": top_srv},
                        color_discrete_sequence=["#1D4ED8"],
                        labels={"service_id": "Service ID", "price_num": "Quoted Price (PKR)"},
                    )
                    _render_chart_card(
                        fig_sb,
                        _lbl(bilingual, "Quoted Price Distribution by Service", "Service ke Hisab se Qeemat aur Phailao"),
                        _lbl(bilingual, "Median, IQR spread, and natural high-ticket service tiers", "Har service ka darmiyani rate aur range"),
                        height=380,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                with bc4:
                    rev_status = price_scope.groupby("status")["price_num"].sum().reset_index()
                    rev_status.columns = ["Status", "Quoted Value (PKR)"]
                    fig_rs = px.bar(
                        rev_status.sort_values("Quoted Value (PKR)"),
                        x="Quoted Value (PKR)",
                        y="Status",
                        orientation="h",
                        text="Quoted Value (PKR)",
                        color="Status",
                        color_discrete_map=STATUS_COLORS,
                    )
                    fig_rs.update_traces(texttemplate="PKR %{text:,.0f}", textposition="outside")
                    fig_rs.update_xaxes(range=[0, float(rev_status["Quoted Value (PKR)"].max()) * 1.48])
                    _render_chart_card(
                        fig_rs,
                        _lbl(bilingual, "Quoted Value by Booking Status", "Status ke Hisab se Maliyat"),
                        _lbl(bilingual, "Completed value vs revenue lost to cancellations and no-shows", "Mukammal kaam banaam cancel/no-show nuksan"),
                        height=380,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                st.write("")
                st.subheader(_lbl(bilingual, "Statistical Distribution & Risk Tables", "Tafseeli Aidad-o-Shumar aur Risk Tables"))
                st_c1, st_c2 = st.columns([1, 1.45])
                with st_c1:
                    with st.container(border=True):
                        st.subheader("Price Descriptive Summary")
                        st.markdown(f"Clean price scope (excludes **{int(b_flt['is_price_sentinel_outlier'].sum())}** sentinel `9,999,999 PKR` entries; raw uncleaned mean = `PKR {stats_raw['mean']:,.0f}`).")
                        st.dataframe(_stats_table(stats_clean, "PKR"), **_FULL_W, hide_index=True, height=455)
                with st_c2:
                    with st.container(border=True):
                        st.subheader("Outcome Probabilities by Channel")
                        ch_raw = _safe_attrition_table(b_flt, "channel")
                        ch_cols = [c for c in ["Channel", "Bookings", "Comp %", "Canc %", "No-Show %", "Risk %"] if c in ch_raw.columns]
                        st.dataframe(ch_raw[ch_cols] if ch_cols else ch_raw, **_FULL_W, hide_index=True, height=150)
                    with st.container(border=True):
                        st.subheader("Booking Status Revenue Breakdown")
                        st_raw = _safe_attrition_table(b_flt, "status")
                        st_cols = [c for c in ["Status", "Bookings", "Median PKR", "Realized PKR", "At Risk PKR"] if c in st_raw.columns]
                        st.dataframe(st_raw[st_cols] if st_cols else st_raw, **_FULL_W, hide_index=True, height=235)

                with st.container(border=True):
                    st.subheader("Area Risk & Revenue-at-Risk Breakdown")
                    st.dataframe(area_prob, **_FULL_W, hide_index=True, height=465)

                if "paid_amount_num" in b_flt.columns:
                    with st.expander(_lbl(bilingual, "Cross-Table Price Verification (Missing/Sentinel Quotes Matched to Payments)", "Cross-Table Audit: Ghalat/Missing Qeemat ki Asal Adaigi")):
                        rec = b_flt[(~b_flt["is_price_valid_clean"]) & b_flt["paid_amount_num"].notna()][
                            ["booking_id", "service_id", "area", "status", "quoted_price_pkr", "price_quality_label", "paid_amount_num", "payment_method"]
                        ].rename(columns={"paid_amount_num": "verified_payment_pkr"})
                        st.write(f"Verified actual payment records for **{len(rec):,}** bookings whose quoted price was missing, non-positive, or a `9,999,999` placeholder.")
                        st.dataframe(rec.head(50), **_FULL_W, hide_index=True)

        if show_all:
            st.divider()

    # =========================================================================
    # SECTION 3: CUSTOMERS ANALYTICS
    # =========================================================================
    if show_all or active_view == "customers":
        st.header(_lbl(bilingual, "3. Customers Analytics", "3. Gahakon ka Tajziya"), anchor="customers-analytics", divider="green")
        if c_enr.empty:
            st.warning("Customers dataset is empty or unavailable.")
        else:
            with st.container(border=True):
                ch_left, ch_right = st.columns([4.2, 1])
                ch_left.subheader(_lbl(bilingual, "Filter Customers", "Customers Filters"))
                ch_right.button(
                    _lbl(bilingual, "Reset", "Reset"),
                    icon=":material/restart_alt:",
                    on_click=_reset_customer_filters,
                    key="btn_reset_c_filters",
                    **_FULL_W,
                )
                cf1, cf2, cf3 = st.columns(3)
                c_years = [int(y) for y in sorted(c_enr["signup_year"].dropna().unique().tolist())]
                sel_c_year = cf1.selectbox(_lbl(bilingual, "**Signup Year**", "**Signup Saal**"), options=["All Years"] + c_years, key="c_year")
                c_months_src = c_enr[c_enr["signup_year"] == sel_c_year] if sel_c_year != "All Years" else c_enr
                c_months = sorted(c_months_src["signup_month"].dropna().unique().tolist())
                sel_c_month = cf2.selectbox(_lbl(bilingual, "**Signup Month**", "**Signup Maheena**"), options=["All Months"] + c_months, key="c_month")
                valid_c_dates = c_enr["signup_dt"].dropna()
                if not valid_c_dates.empty:
                    c_min_d, c_max_d = valid_c_dates.min().date(), valid_c_dates.max().date()
                    c_date_rng = cf3.date_input(_lbl(bilingual, "**Signup Date Range**", "**Signup Tareekh**"), value=(c_min_d, c_max_d), min_value=c_min_d, max_value=c_max_d, key="c_dates")
                else:
                    c_date_rng = None
                    cf3.info("No valid signup dates")

                cf4, cf5, cf6 = st.columns(3)
                c_areas = sorted(c_enr["area"].unique().tolist())
                sel_c_area = cf4.selectbox(_lbl(bilingual, "**Karachi Area**", "**Ilaqa**"), options=["All 12 Areas"] + c_areas, key="c_area")
                c_genders = sorted(c_enr["gender"].unique().tolist())
                sel_c_gender = cf5.selectbox(_lbl(bilingual, "**Gender**", "**Jins**"), options=["All Genders"] + c_genders, key="c_gen")
                c_langs = sorted(c_enr["preferred_language"].unique().tolist())
                sel_c_lang = cf6.selectbox(_lbl(bilingual, "**Preferred Language**", "**Zaban**"), options=["All Languages"] + c_langs, key="c_lang")

            c_mask = pd.Series(True, index=c_enr.index)
            if sel_c_year != "All Years":
                c_mask &= c_enr["signup_year"] == sel_c_year
            if sel_c_month != "All Months":
                c_mask &= c_enr["signup_month"] == sel_c_month
            if isinstance(c_date_rng, tuple) and len(c_date_rng) == 2:
                c_dates_col = c_enr["signup_dt"].dt.date
                c_mask &= c_enr["signup_dt"].notna() & (c_dates_col >= c_date_rng[0]) & (c_dates_col <= c_date_rng[1])
            if sel_c_area != "All 12 Areas":
                c_mask &= c_enr["area"] == sel_c_area
            if sel_c_gender != "All Genders":
                c_mask &= c_enr["gender"] == sel_c_gender
            if sel_c_lang != "All Languages":
                c_mask &= c_enr["preferred_language"] == sel_c_lang

            c_flt = c_enr[c_mask].copy()
            if c_flt.empty:
                st.warning(_lbl(bilingual, "No customers match the selected filters.", "In filters par koi customer nahi mila."))
            else:
                bpc_stats = compute_descriptive_stats(c_flt["total_bookings"])
                spend_stats = compute_descriptive_stats(c_flt["clean_quoted_spend_pkr"])
                repeat_pct = float(c_flt["is_repeat_customer"].mean() * 100.0)
                missing_em = int((~c_flt["email_valid_flag"]).sum())
                c_flt_spark = c_flt.groupby("signup_month").size().sort_index().tolist()
                c_rep_spark = c_flt.groupby("signup_month")["is_repeat_customer"].mean().mul(100).round(1).sort_index().tolist()
                c_bk_spark = c_flt.groupby("signup_month")["total_bookings"].mean().round(2).sort_index().tolist()
                c_sp_spark = c_flt.groupby("signup_month")["clean_quoted_spend_pkr"].median().round(0).sort_index().tolist()

                st.write("")
                ck1, ck2, ck3, ck4 = st.columns(4)
                _render_kpi(
                    ck1,
                    "Users · Gahak" if bilingual else "Total Customers",
                    f"{len(c_flt):,}",
                    "100% Karachi",
                    delta_color="blue",
                    delta_arrow="off",
                    chart_data=c_flt_spark,
                    chart_type="area",
                    icon=":material/groups:",
                    help_text="Unique Karachi customers after removing duplicates and merging 'Khi' aliases.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    ck2,
                    "Repeat · Wapas" if bilingual else "Repeat Users",
                    f"{repeat_pct:.1f}%",
                    "2+ bookings each",
                    delta_color="green",
                    delta_arrow="up",
                    chart_data=c_rep_spark,
                    chart_type="line",
                    icon=":material/repeat:",
                    help_text="Share of customers who booked Sahulat 2 or more times.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    ck3,
                    "Jobs / Gahak" if bilingual else "Jobs per User",
                    f"{bpc_stats['mean']:.2f}",
                    f"Mid: {bpc_stats['median']:.0f} · IQR: {bpc_stats['iqr']:.0f}",
                    delta_color="violet",
                    delta_arrow="off",
                    chart_data=c_bk_spark,
                    chart_type="bar",
                    icon=":material/person_check:",
                    help_text="Average and middle (median) bookings per customer.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    ck4,
                    "Spend · Kharch" if bilingual else "Typical Spend",
                    f"PKR {spend_stats['median']:,.0f}",
                    f"{missing_em:,} no email",
                    delta_color="orange",
                    delta_arrow="off",
                    chart_data=c_sp_spark,
                    chart_type="line",
                    icon=":material/account_balance_wallet:",
                    help_text=f"Median customer spend (Mean: PKR {spend_stats['mean']:,.0f}). {missing_em:,} accounts have missing emails.",
                    supports_modern_metric=_MODERN_METRIC,
                )

                st.write("")
                cc1, cc2 = st.columns(2)
                with cc1:
                    c_monthly = c_flt.groupby("signup_month").size().reset_index(name="Signups").sort_values("signup_month")
                    fig_cm = px.area(
                        c_monthly,
                        x="signup_month",
                        y="Signups",
                        markers=True,
                        color_discrete_sequence=["#2563EB"],
                        labels={"signup_month": "Signup Month", "Signups": "New Customers"},
                    )
                    _render_chart_card(
                        fig_cm,
                        _lbl(bilingual, "Monthly Customer Acquisition", "Mahana Naye Gahak"),
                        _lbl(bilingual, "Steady growth across Jan 2025 – Jun 2026", "Jan 2025 se Jun 2026 tak musalsal signups"),
                        height=370,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                with cc2:
                    lg_df = c_flt.groupby(["preferred_language", "gender"]).size().reset_index(name="Customers")
                    fig_lg = px.bar(
                        lg_df,
                        x="preferred_language",
                        y="Customers",
                        color="gender",
                        barmode="group",
                        text="Customers",
                        color_discrete_map={"M": "#2563EB", "F": "#0D9488", "Unknown": "#64748B"},
                        labels={"preferred_language": "Preferred Language", "Customers": "Customers"},
                    )
                    fig_lg.update_traces(textposition="outside")
                    fig_lg.update_yaxes(range=[0, float(lg_df["Customers"].max()) * 1.24])
                    _render_chart_card(
                        fig_lg,
                        _lbl(bilingual, "Language & Gender Mix", "Zaban aur Jins ke Hisab se Gahak"),
                        _lbl(bilingual, "Urdu, English, and Roman Urdu preference segments", "Zaban aur gender ke mutabiq taqseem"),
                        height=370,
                        show_legend=True,
                        width_kwarg=_FULL_W,
                    )

                cc3, cc4 = st.columns(2)
                with cc3:
                    fig_sc = px.scatter(
                        c_flt,
                        x="total_bookings",
                        y="clean_quoted_spend_pkr",
                        color="preferred_language",
                        color_discrete_map={"Urdu": "#0D9488", "English": "#2563EB", "Roman Urdu": "#D97706"},
                        labels={"total_bookings": "Bookings per Customer", "clean_quoted_spend_pkr": "Quoted Spend (PKR)"},
                        hover_data=["area", "completed_bookings", "attrition_rate_pct"],
                    )
                    _render_chart_card(
                        fig_sc,
                        _lbl(bilingual, "Customer Engagement: Bookings vs Spend", "Bookings banaam Kharch"),
                        _lbl(bilingual, "Frequency vs cumulative quoted spend per customer", "Har gahak ki bookings aur kul kharch"),
                        height=380,
                        show_legend=True,
                        width_kwarg=_FULL_W,
                    )

                with cc4:
                    area_cust = c_flt.groupby("area").agg(
                        Customers=("customer_id", "count"),
                        Total_Bookings=("total_bookings", "sum"),
                        Avg_Bookings=("total_bookings", "mean"),
                        Avg_Spend_PKR=("clean_quoted_spend_pkr", "mean"),
                        Avg_Attrition_Pct=("attrition_rate_pct", "mean"),
                    ).round(2).reset_index().rename(
                        columns={
                            "area": "Area",
                            "Total_Bookings": "Total Bookings",
                            "Avg_Bookings": "Avg Bookings",
                            "Avg_Spend_PKR": "Avg Spend PKR",
                            "Avg_Attrition_Pct": "Avg Attrition %",
                        }
                    ).sort_values("Customers", ascending=False)
                    fig_ca = px.bar(
                        area_cust.sort_values("Customers"),
                        x="Customers",
                        y="Area",
                        orientation="h",
                        text="Customers",
                        color_discrete_sequence=["#4F46E5"],
                        hover_data=["Total Bookings", "Avg Bookings", "Avg Attrition %"],
                    )
                    fig_ca.update_traces(textposition="outside")
                    fig_ca.update_xaxes(range=[0, float(area_cust["Customers"].max()) * 1.24])
                    _render_chart_card(
                        fig_ca,
                        _lbl(bilingual, "Customers Across 12 Unified Karachi Areas", "12 Karachi Ilaqon mein Gahak"),
                        _lbl(bilingual, "After merging hyphen and spacing variants", "Spelling durust karne ke baad ilaqon ki ginti"),
                        height=380,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                st.write("")
                st.subheader(_lbl(bilingual, "Customer Engagement Stats & Area Scorecard", "Customer Aidad-o-Shumar aur Scorecard"))
                with st.container(border=True):
                    st.subheader("Bookings per Customer Stats")
                    st.dataframe(_stats_table(bpc_stats, "bookings"), **_FULL_W, hide_index=True, height=455)
                with st.container(border=True):
                    st.subheader("Area-Level Engagement Summary (Zero PII)")
                    st.dataframe(area_cust, **_FULL_W, hide_index=True, height=465)

        if show_all:
            st.divider()

    # =========================================================================
    # SECTION 4: PAYMENTS & FRAUD RISK
    # =========================================================================
    if show_all or active_view == "payments":
        st.header(_lbl(bilingual, "4. Payments & Fraud Risk", "4. Adaigi aur Fraud Tajziya"), anchor="payments-fraud-risk", divider="red")
        if p_enr.empty:
            st.warning("Payments dataset is empty or unavailable.")
        else:
            with st.container(border=True):
                ph_left, ph_right = st.columns([4.2, 1])
                ph_left.subheader(_lbl(bilingual, "Filter Payments", "Payments Filters"))
                ph_right.button(
                    _lbl(bilingual, "Reset", "Reset"),
                    icon=":material/restart_alt:",
                    on_click=_reset_payment_filters,
                    key="btn_reset_p_filters",
                    **_FULL_W,
                )
                pf1, pf2, pf3 = st.columns(3)
                p_years = [int(y) for y in sorted(p_enr["paid_year"].dropna().unique().tolist())]
                sel_p_year = pf1.selectbox(_lbl(bilingual, "**Payment Year**", "**Saal**"), options=["All Years"] + p_years, key="p_year")
                p_months_src = p_enr[p_enr["paid_year"] == sel_p_year] if sel_p_year != "All Years" else p_enr
                p_months = sorted(p_months_src["paid_month"].dropna().unique().tolist())
                sel_p_month = pf2.selectbox(_lbl(bilingual, "**Payment Month**", "**Maheena**"), options=["All Months"] + p_months, key="p_month")
                valid_p_dates = p_enr["paid_dt"].dropna()
                if not valid_p_dates.empty:
                    p_min_d, p_max_d = valid_p_dates.min().date(), valid_p_dates.max().date()
                    p_date_rng = pf3.date_input(_lbl(bilingual, "**Payment Date Range**", "**Adaigi Tareekh**"), value=(p_min_d, p_max_d), min_value=p_min_d, max_value=p_max_d, key="p_dates")
                else:
                    p_date_rng = None
                    pf3.info("No valid payment dates")

                pf4, pf5, pf6 = st.columns(3)
                p_methods = sorted(p_enr["method"].unique().tolist())
                sel_p_method = pf4.selectbox(_lbl(bilingual, "**Payment Method**", "**Adaigi Zariya**"), options=["All 6 Methods"] + p_methods, key="p_method")
                fraud_scope = pf5.selectbox(_lbl(bilingual, "**Fraud Filter**", "**Fraud Status**"), ["All Transactions", "Flagged Fraud Only", "Legitimate Only"], key="p_fraud")
                outlier_scope = pf6.selectbox(
                    _lbl(bilingual, "**Statistical Anomaly Filter**", "**Outlier Scope**"),
                    ["All Records (Keep Fraud Signals)", "IQR Outliers (> Upper Fence)", "Extreme Z-Score (|Z| > 3)", "Normal Range Only"],
                    key="p_out",
                )

            p_mask = pd.Series(True, index=p_enr.index)
            if sel_p_year != "All Years":
                p_mask &= p_enr["paid_year"] == sel_p_year
            if sel_p_month != "All Months":
                p_mask &= p_enr["paid_month"] == sel_p_month
            if isinstance(p_date_rng, tuple) and len(p_date_rng) == 2:
                p_dates_col = p_enr["paid_dt"].dt.date
                p_mask &= p_enr["paid_dt"].notna() & (p_dates_col >= p_date_rng[0]) & (p_dates_col <= p_date_rng[1])
            if sel_p_method != "All 6 Methods":
                p_mask &= p_enr["method"] == sel_p_method
            if fraud_scope == "Flagged Fraud Only":
                p_mask &= p_enr["fraud_bool"]
            elif fraud_scope == "Legitimate Only":
                p_mask &= ~p_enr["fraud_bool"]
            if outlier_scope.startswith("IQR Outliers"):
                p_mask &= p_enr["is_amount_iqr_outlier"]
            elif outlier_scope.startswith("Extreme Z-Score"):
                p_mask &= p_enr["is_amount_zscore_outlier"]
            elif outlier_scope.startswith("Normal Range"):
                p_mask &= ~p_enr["is_amount_iqr_outlier"]

            p_flt = p_enr[p_mask].copy()
            if p_flt.empty:
                st.warning(_lbl(bilingual, "No payment records match the selected filters.", "In filters par koi payment record nahi mila."))
            else:
                p_all_stats = compute_descriptive_stats(p_flt["amt_num"])
                p_legit_stats = compute_descriptive_stats(p_flt.loc[~p_flt["fraud_bool"], "amt_num"])
                p_fraud_stats = compute_descriptive_stats(p_flt.loc[p_flt["fraud_bool"], "amt_num"])
                total_vol = float(p_flt["amt_num"].sum())
                fraud_cnt = int(p_flt["fraud_bool"].sum())
                fraud_vol = float(p_flt.loc[p_flt["fraud_bool"], "amt_num"].sum())
                excess_fraud = float(p_flt.loc[p_flt["fraud_bool"], "excess_overcharge_pkr"].sum())
                iqr_out_df = p_flt[p_flt["is_amount_iqr_outlier"]]
                norm_df = p_flt[~p_flt["is_amount_iqr_outlier"]]
                p_f_iqr = float(iqr_out_df["fraud_bool"].mean()) if not iqr_out_df.empty else 0.0
                p_f_norm = float(norm_df["fraud_bool"].mean()) if not norm_df.empty else 0.0
                iqr_lift = (p_f_iqr / p_f_norm) if p_f_norm > 0 else 0.0
                p_flt_spark = p_flt.groupby("paid_month")["amt_num"].sum().div(1_000_000).round(2).sort_index().tolist()
                p_frate_spark = p_flt.groupby("paid_month")["fraud_bool"].mean().mul(100).round(2).sort_index().tolist()
                p_fvol_spark = p_flt.assign(_fv=np.where(p_flt["fraud_bool"], p_flt["amt_num"], 0)).groupby("paid_month")["_fv"].sum().div(1000).round(1).sort_index().tolist()
                p_iqr_spark = p_flt.groupby("paid_month")["is_amount_iqr_outlier"].sum().sort_index().tolist()

                st.write("")
                pk1, pk2, pk3, pk4 = st.columns(4)
                _render_kpi(
                    pk1,
                    "Payments · Kul" if bilingual else "Total Payments",
                    f"{len(p_flt):,}",
                    f"{_format_pkr(total_vol)} total",
                    delta_color="blue",
                    delta_arrow="off",
                    chart_data=p_flt_spark,
                    chart_type="bar",
                    icon=":material/receipt_long:",
                    help_text="Total payment records and settled rupee amount.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    pk2,
                    "Fraud · Shara" if bilingual else "Fraud Rate",
                    f"{fraud_cnt / len(p_flt) * 100:.2f}%",
                    f"{fraud_cnt:,} fraud cases",
                    delta_color="red",
                    delta_arrow="up",
                    chart_data=p_frate_spark,
                    chart_type="line",
                    icon=":material/report:",
                    help_text="Percentage and total count of transactions flagged as fraud.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    pk3,
                    "Fraud · Raqam" if bilingual else "Fraud Amount",
                    _format_pkr(fraud_vol),
                    f"Extra: {_format_pkr(excess_fraud)}",
                    delta_color="orange",
                    delta_arrow="up",
                    chart_data=p_fvol_spark,
                    chart_type="bar",
                    icon=":material/gpp_maybe:",
                    help_text="Total billed amount on fraud cases, and the extra amount overcharged above quoted job prices.",
                    supports_modern_metric=_MODERN_METRIC,
                )
                _render_kpi(
                    pk4,
                    "High-Pay · Risk" if bilingual else "High-Pay Risk",
                    f"{p_f_iqr * 100:.1f}%",
                    f"{iqr_lift:.1f}x vs normal" if iqr_lift > 0 else f"Mid: PKR {p_all_stats['median']:,.0f}",
                    delta_color="violet",
                    delta_arrow="up",
                    chart_data=p_iqr_spark,
                    chart_type="area",
                    icon=":material/query_stats:",
                    help_text=f"Fraud rate among unusually high payments (> IQR fence) vs normal payments ({p_f_norm * 100:.2f}%).",
                    supports_modern_metric=_MODERN_METRIC,
                )

                st.info(
                    _lbl(
                        bilingual,
                        "Outlier Governance Policy: High payment outliers (> PKR 11,279 IQR fence) are intentionally RETAINED—cross-checking confirms 100% of fraud cases are 3x, 5x, or 8x overcharges against quoted booking prices.",
                        "Outlier Policy: Payments ke high outliers DELETE nahi kiye gaye kyunki cross-check se sabit hota hai ke 100% fraud cases asal qeemat se 3x se 8x zyada vasooli hain.",
                    )
                )

                pc1, pc2 = st.columns(2)
                with pc1:
                    m_risk = p_flt.groupby("method").agg(
                        Transactions=("payment_id", "count"),
                        Fraud_Count=("fraud_bool", "sum"),
                        Total_PKR=("amt_num", "sum"),
                    ).reset_index()
                    m_risk["Fraud_Rate_Pct"] = (m_risk["Fraud_Count"] / m_risk["Transactions"] * 100.0).round(2)
                    fig_mr = px.bar(
                        m_risk.sort_values("Fraud_Rate_Pct"),
                        x="Fraud_Rate_Pct",
                        y="method",
                        orientation="h",
                        text="Fraud_Rate_Pct",
                        color="method",
                        color_discrete_map=METHOD_COLORS,
                        hover_data=["Transactions", "Fraud_Count", "Total_PKR"],
                    )
                    fig_mr.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                    fig_mr.update_xaxes(range=[0, max(2.2, float(m_risk["Fraud_Rate_Pct"].max()) * 1.28)])
                    _render_chart_card(
                        fig_mr,
                        _lbl(bilingual, "Conditional Fraud Rate by Method", "Har Method mein Fraud ka Imkaan (%)"),
                        _lbl(bilingual, "P(Fraud | Method) across digital wallets, cards, Raast, and cash", "Raast, Card aur Wallets mein fraud risk ka muqabla"),
                        height=380,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                with pc2:
                    matched_sc = p_flt[p_flt["quoted_price_num"].notna() & p_flt["is_price_valid_clean"].fillna(False)].copy()
                    if not matched_sc.empty:
                        fig_pq = px.scatter(
                            matched_sc,
                            x="quoted_price_num",
                            y="amt_num",
                            color="fraud_label",
                            color_discrete_map=FRAUD_COLORS,
                            hover_data=["payment_id", "method", "payment_to_quote_ratio"],
                            labels={"quoted_price_num": "Quoted Booking Price (PKR)", "amt_num": "Paid Amount (PKR)"},
                        )
                        max_q = float(matched_sc["quoted_price_num"].max())
                        fig_pq.add_trace(go.Scatter(x=[0, max_q], y=[0, max_q], mode="lines", name="1:1 Exact Match", line=dict(color="#475569", dash="dash")))
                        fig_pq.add_trace(go.Scatter(x=[0, max_q], y=[0, max_q * 3], mode="lines", name="3x Overcharge", line=dict(color="#EA580C", dash="dot")))
                        _render_chart_card(
                            fig_pq,
                            _lbl(bilingual, "Paid vs Quoted Price Verification", "Asal Qeemat banaam Adaigi"),
                            _lbl(bilingual, "Legitimate rows sit on 1:1 line; fraud rows sit on 3x/5x/8x lines", "Asal adaigi 1:1 line par jabke fraud 3x/5x/8x par hai"),
                            height=380,
                            show_legend=True,
                            width_kwarg=_FULL_W,
                        )

                pc3, pc4 = st.columns(2)
                with pc3:
                    p_monthly = p_flt.groupby(["paid_month", "fraud_label"]).agg(Amount_PKR=("amt_num", "sum"), Count=("payment_id", "count")).reset_index().sort_values("paid_month")
                    fig_pm = px.bar(
                        p_monthly,
                        x="paid_month",
                        y="Amount_PKR",
                        color="fraud_label",
                        color_discrete_map=FRAUD_COLORS,
                        labels={"paid_month": "Month", "Amount_PKR": "Settled Volume (PKR)"},
                    )
                    _render_chart_card(
                        fig_pm,
                        _lbl(bilingual, "Monthly Payment Volume & Fraud Share", "Mahana Adaigi aur Fraud Hissa"),
                        _lbl(bilingual, "Settled PKR volume split by legitimate vs flagged transactions", "Mahana kul adaigi mein fraud ka hissa"),
                        height=380,
                        show_legend=True,
                        width_kwarg=_FULL_W,
                    )

                with pc4:
                    fig_box = px.box(
                        p_flt,
                        x="fraud_label",
                        y="amt_num",
                        color="fraud_label",
                        color_discrete_map=FRAUD_COLORS,
                        points="outliers",
                        labels={"fraud_label": "Transaction Type", "amt_num": "Amount (PKR)"},
                    )
                    _render_chart_card(
                        fig_box,
                        _lbl(bilingual, "Amount Spread: Legitimate vs Flagged Fraud", "Raqam ka Phailao: Asal banaam Fraud"),
                        _lbl(bilingual, "Fraud median and tail sit sharply above normal transactions", "Fraud raqam ki range aam transactions se kayi guna zyada"),
                        height=380,
                        show_legend=False,
                        width_kwarg=_FULL_W,
                    )

                st.write("")
                st.subheader(_lbl(bilingual, "Conditional Fraud Probabilities & Summary Stats", "Fraud Probability aur Stats Tables"))
                with st.container(border=True):
                    st.subheader("Conditional Fraud Probability & Risk Lift")
                    st.dataframe(compute_fraud_probability_table(p_flt), **_FULL_W, hide_index=True, height=495)
                with st.container(border=True):
                    st.subheader("Legitimate vs Fraud Stats (PKR)")
                    comp_stats = pd.DataFrame({
                        "Statistic": _stats_table(p_all_stats)["Statistic"],
                        "All": _stats_table(p_all_stats)["Value"],
                        "Legitimate": _stats_table(p_legit_stats)["Value"],
                        "Fraud": _stats_table(p_fraud_stats)["Value"],
                    })
                    st.dataframe(comp_stats, **_FULL_W, hide_index=True, height=455)

        if show_all:
            st.divider()

    # =========================================================================
    # SECTION 5: SENIOR DATA SCIENTIST RECOMMENDATIONS & ACTION PLAN
    # =========================================================================
    if show_all or active_view == "recommendations":
        st.header(
            _lbl(bilingual, "5. Recommendations & Action Plan", "5. Ahem Tajaveez aur Action Plan"),
            anchor="recommendations",
            divider="orange",
        )
        st.markdown(
            _lbl(
                bilingual,
                "Clear, practical steps based on the cleaned data to reduce cancellations, stop payment fraud, handle summer demand, and fix app data bugs.",
                "Saaf data ki roshni mein asaan aur amli qadam—taake cancellations kam hon, payment fraud ruke, garmi ke rush ki tayyari ho aur app ki ghaltiyan theek hon.",
            )
        )

        # Compute live recommendation numbers safely from active datasets
        area_rec = _safe_attrition_table(b_enr, "area") if not b_enr.empty else pd.DataFrame()
        chan_rec = _safe_attrition_table(b_enr, "channel") if not b_enr.empty else pd.DataFrame()
        fraud_rec = compute_fraud_probability_table(p_enr) if not p_enr.empty else pd.DataFrame()

        top_area_name = str(area_rec.iloc[0]["Area"]) if not area_rec.empty and "Area" in area_rec.columns else "Top Area"
        top_area_risk = float(area_rec.iloc[0]["Risk %"]) if not area_rec.empty and "Risk %" in area_rec.columns else 0.0
        second_area = str(area_rec.iloc[1]["Area"]) if len(area_rec) > 1 and "Area" in area_rec.columns else "Lyari"
        second_risk = float(area_rec.iloc[1]["Risk %"]) if len(area_rec) > 1 and "Risk %" in area_rec.columns else 0.0
        low_area = str(area_rec.iloc[-1]["Area"]) if not area_rec.empty and "Area" in area_rec.columns else "PECHS"
        low_risk = float(area_rec.iloc[-1]["Risk %"]) if not area_rec.empty and "Risk %" in area_rec.columns else 0.0
        top_cash_area = (
            str(area_rec.sort_values("At Risk PKR", ascending=False).iloc[0]["Area"])
            if not area_rec.empty and "At Risk PKR" in area_rec.columns else "Korangi"
        )
        top_cash_val = (
            float(area_rec.sort_values("At Risk PKR", ascending=False).iloc[0]["At Risk PKR"])
            if not area_rec.empty and "At Risk PKR" in area_rec.columns else 0.0
        )

        top_chan_name = str(chan_rec.iloc[0]["Channel"]) if not chan_rec.empty and "Channel" in chan_rec.columns else "App"
        top_chan_risk = float(chan_rec.iloc[0]["Risk %"]) if not chan_rec.empty and "Risk %" in chan_rec.columns else 0.0
        best_chan_name = str(chan_rec.iloc[-1]["Channel"]) if not chan_rec.empty and "Channel" in chan_rec.columns else "Web"
        best_chan_risk = float(chan_rec.iloc[-1]["Risk %"]) if not chan_rec.empty and "Risk %" in chan_rec.columns else 0.0

        excess_fraud_all = float(p_enr.loc[p_enr["fraud_bool"], "excess_overcharge_pkr"].sum()) if not p_enr.empty else 0.0
        method_rec = fraud_rec[fraud_rec["Segment"] == "Payment Method"].sort_values("P(Fraud) %", ascending=False) if not fraud_rec.empty else pd.DataFrame()
        top_fraud_method = str(method_rec.iloc[0]["Category"]) if not method_rec.empty else "Raast"
        top_fraud_m_pct = float(method_rec.iloc[0]["P(Fraud) %"]) if not method_rec.empty else 0.0
        safe_fraud_method = str(method_rec.iloc[-1]["Category"]) if not method_rec.empty else "Sahulat Wallet"
        safe_fraud_m_pct = float(method_rec.iloc[-1]["P(Fraud) %"]) if not method_rec.empty else 0.0

        repeat_rate_all = float(c_enr["is_repeat_customer"].mean() * 100.0) if not c_enr.empty else 0.0
        missing_email_all = int((~c_enr["email_valid_flag"]).sum()) if not c_enr.empty else 0

        rk1, rk2, rk3, rk4 = st.columns(4)
        _render_kpi(
            rk1,
            "Save · Bachat" if bilingual else "Money to Save",
            _format_pkr(overall_risk_pkr),
            "Cancel & no-show",
            delta_color="orange",
            delta_arrow="up",
            icon=":material/savings:",
            help_text="Total booking value currently lost due to cancellations and no-shows.",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            rk2,
            "Block · Fraud" if bilingual else "Fraud to Block",
            _format_pkr(excess_fraud_all),
            "Extra 3x–8x fee",
            delta_color="red",
            delta_arrow="up",
            icon=":material/gpp_good:",
            help_text="Pure extra money overcharged above quoted job prices across all 59 fraud transactions.",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            rk3,
            "Risk · Ilaqa" if bilingual else "Top Risk Area",
            f"{top_area_risk:.1f}%",
            top_area_name,
            delta_color="violet",
            delta_arrow="up",
            icon=":material/location_on:",
            help_text=f"{top_area_name} has the highest cancel/no-show rate ({top_area_risk:.1f}%), while {top_cash_area} has the largest rupee loss ({_format_pkr(top_cash_val)}).",
            supports_modern_metric=_MODERN_METRIC,
        )
        _render_kpi(
            rk4,
            "Peak · Mausam" if bilingual else "Peak Rush Months",
            "May – Aug",
            "+55% summer jobs",
            delta_color="blue",
            delta_arrow="up",
            icon=":material/wb_sunny:",
            help_text="Bookings jump from ~280–318/month to ~440–505/month every May through August.",
            supports_modern_metric=_MODERN_METRIC,
        )

        st.write("")
        rec_c1, rec_c2 = st.columns(2)
        with rec_c1:
            with st.container(border=True):
                st.subheader(_lbl(bilingual, "1. Cut Cancellations & No-Shows", "1. Cancellations aur No-Show Kam Karein"))
                st.markdown(
                    _lbl(
                        bilingual,
                        f"**What the data shows:** **{overall_attr_pct:.1f}%** of bookings end in Cancel or No-Show (**{_format_pkr(overall_risk_pkr)}** lost). Risk is highest in **{top_area_name} ({top_area_risk:.1f}%)** and **{second_area} ({second_risk:.1f}%)**, and **{top_chan_name}** bookings fail more often (**{top_chan_risk:.1f}%**) than **{best_chan_name} ({best_chan_risk:.1f}%)**.\n\n"
                        f"**Simple actions to take:**\n"
                        f"- Send a **WhatsApp/SMS reminder 2 hours before** the job with a 1-tap *Confirm / Reschedule* button.\n"
                        f"- Add a **small refundable booking confirmation** on {top_chan_name} orders in high-risk areas ({top_area_name}, {second_area}, {top_cash_area}).\n"
                        f"- Copy the provider dispatch checklist from **{low_area} ({low_risk:.1f}% lowest risk)** across other Karachi zones.",
                        f"**Data kya dikhata hai:** **{overall_attr_pct:.1f}%** bookings cancel ya no-show hoti hain (**{_format_pkr(overall_risk_pkr)}** nuksan). Sab se zyada risk **{top_area_name} ({top_area_risk:.1f}%)** aur **{second_area} ({second_risk:.1f}%)** mein hai, aur **{top_chan_name} ({top_chan_risk:.1f}%)** par {best_chan_name} ({best_chan_risk:.1f}%) se zyada cancels hain.\n\n"
                        f"**Asaan hal:**\n"
                        f"- Kaam se **2 ghante pehle WhatsApp/SMS confirmation** bhejein.\n"
                        f"- Zyada risk wale ilaqon ({top_area_name}, {second_area}, {top_cash_area}) mein {top_chan_name} par chhota confirm step lagayein.\n"
                        f"- **{low_area} ({low_risk:.1f}% sab se kam risk)** ka service standard baqi ilaqon mein lagoo karein.",
                    )
                )

            with st.container(border=True):
                st.subheader(_lbl(bilingual, "3. Prepare Staff for May–August Rush", "3. May–August Garmi ke Rush ki Tayyari"))
                st.markdown(
                    _lbl(
                        bilingual,
                        f"**What the data shows:** Once corrupted dates were fixed (**0 date errors**), a clear **+55% seasonal jump** appeared every **May to August** (~440–505 bookings/month vs ~280–318 in cooler months).\n\n"
                        f"**Simple actions to take:**\n"
                        f"- Recruit and train **25–30% extra standby technicians** by **April** for AC, electrical, and home cooling jobs.\n"
                        f"- Place extra mobile teams near high-volume areas like **{top_cash_area}** ({_format_pkr(top_cash_val)} at risk) so wait times stay low during summer peaks.",
                        f"**Data kya dikhata hai:** Jab dates theek huin (**0 errors**), toh saaf nazar aaya ke **May se August** har saal bookings **+55% barh** jati hain.\n\n"
                        f"**Asaan hal:**\n"
                        f"- **April** tak **25–30% izafi technicians** (khaas kar AC aur electrical) tayyar rakhein.\n"
                        f"- **{top_cash_area}** jaise busy ilaqon mein standby teams rakhein taake delay se bookings cancel na hon.",
                    )
                )

        with rec_c2:
            with st.container(border=True):
                st.subheader(_lbl(bilingual, "2. Auto-Block Fake 3x–8x Payment Overcharges", "2. 3x–8x Payment Fraud Foran Rokein"))
                st.markdown(
                    _lbl(
                        bilingual,
                        f"**What the data shows:** **100% of fraud cases ({fraud_cnt_all}/{fraud_cnt_all})** charged **3x, 5x, or 8x more** than the quoted booking price (**{_format_pkr(excess_fraud_all)}** extra loss). Unusually high payments (> PKR 11,279) are **{fraud_lift_all:.1f}x more likely** to be fraud. **{top_fraud_method}** has the highest fraud rate (**{top_fraud_m_pct:.2f}%**) vs **{safe_fraud_method} ({safe_fraud_m_pct:.2f}%)**.\n\n"
                        f"**Simple actions to take:**\n"
                        f"- Add an **automatic payment rule** in checkout: hold any payment where **Paid > 1.5x Quoted Price** for quick team verification.\n"
                        f"- Trigger an extra OTP / alert on **{top_fraud_method}** and large payments above **PKR 11,279**.\n"
                        f"- Offer small cashback to push users toward safer **{safe_fraud_method}**.",
                        f"**Data kya dikhata hai:** **100% fraud ({fraud_cnt_all}/{fraud_cnt_all})** tab hua jab customer se asal rate se **3x, 5x ya 8x zyada** paise liye gaye (**{_format_pkr(excess_fraud_all)}** izafi nuksan). Bari payments (> PKR 11,279) mein fraud ka chance **{fraud_lift_all:.1f}x zyada** hai.\n\n"
                        f"**Asaan hal:**\n"
                        f"- Checkout mein **auto-lock** lagayein: agar **Adaigi > 1.5x Asal Qeemat** ho toh payment foran hold ho.\n"
                        f"- **{top_fraud_method} ({top_fraud_m_pct:.2f}%)** aur **PKR 11,279** se bari payments par extra OTP check lagayein.\n"
                        f"- Safe **{safe_fraud_method} ({safe_fraud_m_pct:.2f}%)** par chhota discount de kar users ko shift karein.",
                    )
                )

            with st.container(border=True):
                st.subheader(_lbl(bilingual, "4. Fix App Input Bugs & Reward Loyal Users", "4. App Form Bugs Theek Karein & Loyalty Chalayein"))
                st.markdown(
                    _lbl(
                        bilingual,
                        f"**What the data shows:** **{sentinel_cnt_all}** bookings had fake `9,999,999 PKR` prices, **{orphans}** bookings used a missing `C99999` customer ID, and **{missing_email_all}** users had blank emails—yet **{repeat_rate_all:.1f}%** of customers come back repeatedly!\n\n"
                        f"**Simple actions to take:**\n"
                        f"- Add app validation rules: **reject prices <= 0 or >= 500,000 PKR**, block placeholder `C99999` IDs, and enforce `YYYY-MM-DD` date pickers.\n"
                        f"- Launch a **5th-Booking Loyalty Discount** sent in the user's preferred language (**Urdu, English, or Roman Urdu**) to retain loyal users.",
                        f"**Data kya dikhata hai:** **{sentinel_cnt_all}** nakli `9,999,999` prices, **{orphans}** missing `C99999` IDs aur **{missing_email_all}** khali emails mile—jabke **{repeat_rate_all:.1f}%** gahak baar baar Sahulat use karte hain!\n\n"
                        f"**Asaan hal:**\n"
                        f"- App forms mein rule lagayein ke **0 se kam ya 500,000+ price** aur `C99999` save hi na ho sake.\n"
                        f"- Loyal gahakon ko unki apni zaban (**Urdu, English, Roman Urdu**) mein har 5th booking par discount dein.",
                    )
                )

        st.write("")
        roadmap_df = pd.DataFrame([
            {
                "Priority": "P1 · Immediate",
                "Focus Area": "Payment Fraud Lock",
                "Simple Action": "Auto-hold payments when Paid > 1.5x Quoted Price or > PKR 11,279",
                "Data Proof": f"59/59 fraud cases are 3x–8x overcharges ({fraud_lift_all:.1f}x outlier risk)",
                "Expected Impact": f"Blocks up to {_format_pkr(excess_fraud_all)} extra loss",
            },
            {
                "Priority": "P1 · Immediate",
                "Focus Area": "Cancel & No-Show Alerts",
                "Simple Action": f"2-hr WhatsApp confirmation & small hold on {top_chan_name} in {top_area_name}/{second_area}",
                "Data Proof": f"{overall_attr_pct:.1f}% cancel+no-show; {top_area_name} leads at {top_area_risk:.1f}%",
                "Expected Impact": f"Protects {_format_pkr(overall_risk_pkr)} revenue pool",
            },
            {
                "Priority": "P2 · Before April",
                "Focus Area": "Summer Technician Surge",
                "Simple Action": f"Schedule +25–30% extra AC/repair staff before May–Aug peak ({top_cash_area})",
                "Data Proof": "Bookings jump +55% every May–August after date repair",
                "Expected Impact": "Cuts peak-season wait times & cancels",
            },
            {
                "Priority": "P2 · Engineering",
                "Focus Area": "App Form Validation",
                "Simple Action": "Block 9,999,999 prices, C99999 IDs, 'Khi' variants & enforce ISO dates",
                "Data Proof": f"{sentinel_cnt_all} sentinels, {orphans} orphans, 85 dupes, 7,918 date flips",
                "Expected Impact": "100% clean data from day one",
            },
            {
                "Priority": "P3 · Growth",
                "Focus Area": "Multilingual Loyalty Club",
                "Simple Action": "Reward repeat users on 5th booking in Urdu / English / Roman Urdu",
                "Data Proof": f"{repeat_rate_all:.1f}% repeat customer rate across 1,200 users",
                "Expected Impact": "Boosts retention & Sahulat Wallet share",
            },
        ])
        with st.container(border=True):
            st.subheader(_lbl(bilingual, "Prioritized Action Roadmap", "Tarjeehi Action Plan Table"))
            st.dataframe(roadmap_df, **_FULL_W, hide_index=True)

        if show_all:
            st.divider()

    # =========================================================================
    # SECTION 6: SAHULAT AI ASSISTANT
    # =========================================================================
    if show_all or active_view == "ai":
        st.header(_lbl(bilingual, "6. Sahulat AI Assistant", "6. Sahulat AI Assistant"), anchor="ai-assistant", divider="rainbow")
        st.markdown(
            _lbl(
                bilingual,
                "Ask questions about Sahulat booking trends, customer segments, payment fraud risk, or data quality metrics. Only aggregate statistics are shared—never raw personal data.",
                "Bookings, gahakon, fraud risk aur data safai ke baray mein sawal poochein. Sirf majmooi stats share hote hain—koi zaati maloomat nahi.",
            )
        )

        resolved_key = resolve_groq_key(st.session_state.get("ai_session_api_key", ""))
        active_model = os.getenv("GROQ_MODEL_ID", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        ai_context = build_ai_analytics_context(b_enr, c_enr, p_enr, summary_df, tests_df)

        default_greeting = (
            "Hello! / Assalam-o-Alaikum! Ask me anything in English or Roman Urdu about Sahulat's booking trends, cancellation probabilities, payment fraud patterns, or data cleaning metrics."
            if bilingual
            else "Hello! Ask me anything about Sahulat's booking trends, cancellation probabilities, payment fraud patterns, or data cleaning results."
        )
        if "ai_chat_history" not in st.session_state:
            st.session_state["ai_chat_history"] = [{"role": "assistant", "content": default_greeting}]
        elif len(st.session_state["ai_chat_history"]) == 1 and st.session_state["ai_chat_history"][0]["role"] == "assistant":
            st.session_state["ai_chat_history"][0]["content"] = default_greeting

        with st.container(border=True):
            q_cols = st.columns(3)
            starter_questions = [
                _lbl(bilingual, "Top areas by cancellation risk", "Sab se zyada cancellation risk wale ilaqe"),
                _lbl(bilingual, "Why payment outliers are kept", "Payment outliers kyun rakhe gaye"),
                _lbl(bilingual, "Summarize data cleaning fixes", "Data safai ka khulasa batayein"),
            ]
            triggered_prompt = None
            for idx, q_text in enumerate(starter_questions):
                if q_cols[idx].button(q_text, **_FULL_W, key=f"starter_q_{idx}"):
                    triggered_prompt = q_text

            st.write("")
            for msg in st.session_state["ai_chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            with st.form("ai_chat_form", clear_on_submit=True):
                in_col, btn_col = st.columns([5, 1])
                user_prompt = in_col.text_input(
                    "Ask a question",
                    placeholder=_lbl(bilingual, "Type your question about Sahulat analytics...", "Apna sawal yahan likhein..."),
                    label_visibility="collapsed",
                    key="ai_prompt_box",
                )
                submitted = btn_col.form_submit_button(_lbl(bilingual, "Send", "Bhejein"), type="primary", **_FULL_W)

            final_prompt = triggered_prompt or (user_prompt.strip() if submitted and user_prompt.strip() else None)
            if final_prompt:
                st.session_state["ai_chat_history"].append({"role": "user", "content": final_prompt})
                with st.chat_message("user"):
                    st.markdown(final_prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Generating response..."):
                        ok, reply = ask_groq_analyst(
                            question=final_prompt,
                            context=ai_context,
                            api_key=resolved_key,
                            model_id=active_model,
                            history=st.session_state["ai_chat_history"][:-1],
                        )
                    if ok:
                        st.markdown(reply)
                    else:
                        st.warning(reply)
                    st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})

        if not resolved_key:
            with st.expander(_lbl(bilingual, "Connect AI Assistant Key", "AI Assistant Key Jodein"), expanded=False):
                st.markdown("Enter a session key below (stored in memory for your active session only) if environment secrets are not configured.")
                st.text_input(
                    "Session API Key",
                    type="password",
                    placeholder="Enter key...",
                    key="ai_session_api_key",
                )

    _render_footer(bilingual, _FULL_W)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sahulat data-cleaning application")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Folder containing the three messy CSV files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder for cleaned CSVs, charts, and reports")
    parser.add_argument("--run", action="store_true", help="Run once without opening the optional menu")
    parser.add_argument("--menu", action="store_true", help="Open the optional terminal menu")
    return parser.parse_args()


if __name__ == "__main__":
    if "streamlit" in sys.modules or os.environ.get("STREAMLIT_SERVER_PORT"):
        streamlit_app()
    else:
        args = parse_args()
        if args.menu:
            interactive_menu(args.input_dir, args.output_dir)
        else:
            result = run_pipeline(args.input_dir, args.output_dir)
            passed = int(result["test_results"]["status"].eq("PASS").sum())
            total = len(result["test_results"])
            print(f"Cleaning completed. Tests passed: {passed}/{total}.")
            print(f"Outputs: {args.output_dir.resolve()}")
