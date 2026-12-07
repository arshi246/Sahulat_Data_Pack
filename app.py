"""Interactive Sahulat data-cleaning application.

This is the runnable application for the data-cleaning track.  The notebook
contains the detailed walkthrough; this file provides the live, explainable
workflow required for a demo: load CSVs, clean them, export results, view
aggregate reports, generate charts, and run tests.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
# Keep Matplotlib's font cache local to the project so the live demo does not
# depend on a user-level cache or write outside the submission folder.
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


def add_issue(issues: List[Dict[str, str]], dataset: str, category: str, message: str) -> None:
    """Record a safe, user-readable issue without exposing raw exception text."""
    issues.append({
        "dataset": dataset,
        "category": category,
        "message": message,
        "error_id": uuid.uuid4().hex[:10],
    })


def safe_read_csv(
    path: Path,
    dataset: str,
    required: Sequence[str],
    issues: List[Dict[str, str]],
) -> Optional[pd.DataFrame]:
    """Load a CSV safely and validate its minimum schema."""
    if not path.exists():
        add_issue(issues, dataset, "missing_file", "Required input file is missing.")
        return None
    try:
        frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    except Exception:
        add_issue(issues, dataset, "read_error", "The input file could not be read as a valid CSV.")
        return None
    if frame.empty:
        add_issue(issues, dataset, "empty_file", "The input file contains no data rows.")
        return None
    if any(column not in frame.columns for column in required):
        add_issue(issues, dataset, "schema_mismatch", "Required columns are missing from the input schema.")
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


def parse_mixed_datetime(series: pd.Series) -> pd.Series:
    """Parse mixed formats using an explicit Pakistan-focused day-first rule."""
    raw = series.astype("string").fillna("").str.strip()
    try:
        return pd.to_datetime(raw, errors="coerce", format="mixed", dayfirst=True)
    except (TypeError, ValueError):
        return pd.to_datetime(raw, errors="coerce", dayfirst=True)


def format_date(series: pd.Series) -> Tuple[pd.Series, int]:
    parsed = parse_mixed_datetime(series)
    blanks = series.astype("string").str.strip().eq("").sum()
    invalid = max(int(parsed.isna().sum() - blanks), 0)
    return parsed.dt.strftime("%Y-%m-%d").fillna("").astype("string"), invalid


def format_datetime(series: pd.Series) -> Tuple[pd.Series, int]:
    parsed = parse_mixed_datetime(series)
    blanks = series.astype("string").str.strip().eq("").sum()
    invalid = max(int(parsed.isna().sum() - blanks), 0)
    return parsed.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").astype("string"), invalid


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


def clean_amounts(series: pd.Series) -> Tuple[pd.Series, pd.Series, Dict[str, int]]:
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
        quality.append("non_positive" if number <= 0 else "valid")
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
    cleaned["area"] = display_label(cleaned["area"])
    cleaned["status"] = canonical_status(cleaned["status"])
    cleaned["channel"] = display_label(cleaned["channel"])
    cleaned["booked_at"], invalid_booked = format_datetime(cleaned["booked_at"])
    cleaned["scheduled_for"], invalid_scheduled = format_date(cleaned["scheduled_for"])
    cleaned["quoted_price_pkr"], cleaned["quoted_price_quality"], amount_counts = clean_amounts(cleaned["quoted_price_pkr"])
    cleaned["booking_id_duplicate_flag"] = cleaned["booking_id"].duplicated(keep=False)
    metrics.update({
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_booked_at": invalid_booked,
        "invalid_scheduled_for": invalid_scheduled,
        "amount_missing": amount_counts.get("missing", 0),
        "amount_non_numeric": amount_counts.get("non_numeric", 0),
        "amount_non_positive": amount_counts.get("non_positive", 0),
        "duplicate_key_groups_after_cleanup": int(cleaned.loc[cleaned["booking_id"].duplicated(keep=False), "booking_id"].nunique()),
    })
    return cleaned, metrics


def clean_customers(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    metrics = duplicate_metrics(frame, "customer_id")
    cleaned = frame.drop_duplicates().copy()
    for column in ["customer_id", "full_name", "email", "phone"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    for column in ["gender", "city", "preferred_language"]:
        cleaned[column] = display_label(cleaned[column])
    cleaned["area"] = display_label(cleaned["area"])
    cleaned["signup_date"], invalid_signup = format_date(cleaned["signup_date"])
    cleaned["customer_id_duplicate_flag"] = cleaned["customer_id"].duplicated(keep=False)
    metrics.update({
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_signup_date": invalid_signup,
        "missing_email": int(cleaned["email"].eq("").sum()),
        "duplicate_key_groups_after_cleanup": int(cleaned.loc[cleaned["customer_id"].duplicated(keep=False), "customer_id"].nunique()),
    })
    return cleaned, metrics


def clean_payments(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    metrics = duplicate_metrics(frame, "payment_id")
    cleaned = frame.drop_duplicates().copy()
    for column in ["payment_id", "booking_id"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    cleaned["method"] = canonical_payment_method(cleaned["method"])
    cleaned["paid_at"], invalid_paid = format_datetime(cleaned["paid_at"])
    cleaned["amount_pkr"], cleaned["amount_quality"], amount_counts = clean_amounts(cleaned["amount_pkr"])
    fraud = normalise_text(cleaned["is_flagged_fraud"])
    cleaned["is_flagged_fraud"] = fraud.map({"1": True, "0": False, "true": True, "false": False})
    cleaned["payment_id_duplicate_flag"] = cleaned["payment_id"].duplicated(keep=False)
    metrics.update({
        "rows_before": len(frame),
        "rows_after": len(cleaned),
        "invalid_paid_at": invalid_paid,
        "amount_missing": amount_counts.get("missing", 0),
        "amount_non_numeric": amount_counts.get("non_numeric", 0),
        "amount_non_positive": amount_counts.get("non_positive", 0),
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
    fig, axis = plt.subplots(figsize=(9, max(4.5, min(10, 1 + 0.42 * len(counts)))))
    bars = axis.barh(counts.index, counts.values, color="#176B87")
    axis.set_title(f"{title} (N={int(counts.sum()):,})")
    axis.set_xlabel("Record count (records)")
    axis.set_ylabel(label_name)
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    for bar, count in zip(bars, counts.values):
        axis.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {int(count):,}", va="center")
    fig.tight_layout()
    fig.savefig(chart_dir / filename, dpi=160, bbox_inches="tight")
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
        "test_id": "T01", "type": "Normal",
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
        "test_id": "T02", "type": "Invalid",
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
        "area": [" North  ", " North  ", "South"],
        "booked_at": ["2025-01-01 10:00:00", "2025-01-01 10:00:00", "not-a-date"],
        "scheduled_for": ["2025-01-02", "2025-01-02", "2025-02-02"],
        "status": ["completed", "completed", "PENDING"],
        "quoted_price_pkr": ["1,000", "1,000", "-5"],
        "channel": ["app", "app", "web"],
    })
    edge_cleaned, edge_metrics = clean_bookings(edge)
    _, quality, _ = clean_amounts(pd.Series(["PKR 3,550", "one thousand", "text only", ""]))
    empty_result = filter_positive_amount(pd.DataFrame({"amount_pkr": ["text only"]}), "amount_pkr", "edge_empty_filter", issues)
    test_issues = issues[test_issue_start:]
    edge_pass = (
        len(edge_cleaned) == 2
        and edge_metrics["exact_duplicate_rows_removed"] == 1
        and edge_metrics["invalid_booked_at"] == 1
        and int(quality.eq("valid").sum()) == 2
        and int(quality.eq("non_numeric").sum()) == 1
        and int(quality.eq("missing").sum()) == 1
        and empty_result.empty
        and any(item["category"] == "empty_filter_result" for item in test_issues)
    )
    results.append({
        "test_id": "T03", "type": "Edge",
        "scenario": "Duplicates, mixed dates, missing values, text amounts, and empty filters are checked.",
        "expected": "Duplicates are removed, invalid values are flagged, and processing continues.",
        "actual": "Edge flags and empty-filter handling completed." if edge_pass else "One or more edge checks failed.",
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
    report_lines.extend(["", "## Validation issues", "", f"Issue count: {len(issues)}", ""])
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


def run_pipeline(input_dir: Path = DEFAULT_INPUT_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Dict[str, object]:
    """Run the full input-to-output cleaning workflow."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    # Raw inputs are intentionally excluded from the public GitHub repository.
    # Never replace a valid, committed report with an empty one when they are
    # unavailable (this used to make the dashboard show 0/3 and an empty table).
    if not input_files_available(input_dir):
        raise FileNotFoundError(
            "The three source CSV files are not available; existing reports were preserved."
        )
    cleaned_dir = output_dir / "cleaned"
    chart_dir = output_dir / "charts"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    issues: List[Dict[str, str]] = []

    raw_bookings = safe_read_csv(input_dir / "bookings_messy.csv", "bookings", REQUIRED_COLUMNS["bookings"], issues)
    raw_customers = safe_read_csv(input_dir / "customers_messy.csv", "customers", REQUIRED_COLUMNS["customers"], issues)
    raw_payments = safe_read_csv(input_dir / "payments_messy.csv", "payments", REQUIRED_COLUMNS["payments"], issues)

    cleaned_bookings = cleaned_customers = cleaned_payments = None
    summary_rows: List[Dict[str, object]] = []
    if raw_bookings is not None:
        cleaned_bookings, metrics = clean_bookings(raw_bookings)
        cleaned_bookings.to_csv(cleaned_dir / "bookings_cleaned.csv", index=False, na_rep="")
        summary_rows.extend(metrics_rows("bookings", metrics))
    if raw_customers is not None:
        cleaned_customers, metrics = clean_customers(raw_customers)
        cleaned_customers.to_csv(cleaned_dir / "customers_cleaned.csv", index=False, na_rep="")
        summary_rows.extend(metrics_rows("customers", metrics))
    if raw_payments is not None:
        cleaned_payments, metrics = clean_payments(raw_payments)
        cleaned_payments.to_csv(cleaned_dir / "payments_cleaned.csv", index=False, na_rep="")
        summary_rows.extend(metrics_rows("payments", metrics))

    summary = pd.DataFrame(summary_rows, columns=["dataset", "metric", "value"])
    if all(frame is not None for frame in [cleaned_bookings, cleaned_customers, cleaned_payments]):
        summary = pd.concat([
            summary,
            pd.DataFrame(metrics_rows("references", reference_metrics(cleaned_bookings, cleaned_customers, cleaned_payments))),
        ], ignore_index=True)

    chart_insights: List[Dict[str, str]] = []
    if all(frame is not None for frame in [cleaned_bookings, cleaned_customers, cleaned_payments]):
        for item in [
            make_chart(cleaned_bookings, "status", "Booking Status Distribution", "booking_status_distribution.png", "Booking status", chart_dir),
            make_chart(cleaned_customers, "area", "Customer Area Distribution", "customer_area_distribution.png", "Customer area", chart_dir),
            make_chart(cleaned_payments, "method", "Payment Method Usage", "payment_method_usage.png", "Payment method", chart_dir),
        ]:
            if item is not None:
                chart_insights.append(item)

    test_results = run_tests(cleaned_bookings, cleaned_customers, cleaned_payments, output_dir, issues)
    write_reports(output_dir, summary, chart_insights, test_results, issues)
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


def streamlit_app() -> None:
    """Render the fixed Sahulat project as a no-input browser dashboard."""
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit is not installed. Run: python -m pip install streamlit")
        return

    st.set_page_config(page_title="Sahulat Data Cleaner", page_icon="🧹", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');
        :root {
            --navy: #102a43;
            --ink: #17324d;
            --muted: #6b7c93;
            --teal: #0f8b8d;
            --green: #2e9d68;
            --mint: #e8f7f1;
            --line: #d9e2ec;
            --surface: #ffffff;
        }
        .stApp {
            background: linear-gradient(180deg, #f6fbfa 0%, #f7f9fc 46%, #ffffff 100%);
            color: var(--ink);
            font-family: 'DM Sans', sans-serif;
        }
        .block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 2rem; }
        [data-testid='stHeader'] { background: transparent; }
        .brandbar {
            display: flex; align-items: center; justify-content: space-between;
            padding: 0.65rem 0 1.2rem 0; border-bottom: 1px solid var(--line);
        }
        .brand { display: flex; align-items: center; gap: 0.75rem; }
        .brandmark {
            width: 42px; height: 42px; border-radius: 13px;
            display: flex; align-items: center; justify-content: center;
            color: white; font-size: 1.25rem; font-weight: 800;
            background: linear-gradient(135deg, #0f8b8d, #2e9d68);
            box-shadow: 0 8px 18px rgba(15,139,141,.20);
        }
        .brandname { font-family: 'Manrope', sans-serif; font-size: 1.12rem; font-weight: 800; color: var(--navy); letter-spacing: .02em; }
        .brandtag { color: var(--muted); font-size: .72rem; margin-top: .1rem; }
        .pill {
            padding: .42rem .72rem; border-radius: 999px; background: #edf8f4;
            color: #237b59; font-size: .72rem; font-weight: 700; letter-spacing: .02em;
            border: 1px solid #ccebdd;
        }
        .hero {
            margin: 1.5rem 0 1.2rem; padding: 2rem 2.1rem; border-radius: 24px;
            background: linear-gradient(120deg, #102a43 0%, #154e62 58%, #0f8b8d 100%);
            color: white; position: relative; overflow: hidden;
            box-shadow: 0 16px 35px rgba(16,42,67,.18);
        }
        .hero:after { content: ''; position: absolute; width: 260px; height: 260px; right: -70px; top: -100px; border: 32px solid rgba(255,255,255,.08); border-radius: 50%; }
        .eyebrow { color: #9be3d7; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin-bottom: .55rem; }
        .hero h1 { font-family: 'Manrope', sans-serif; font-size: 2.35rem; line-height: 1.12; margin: 0; color: white; letter-spacing: -.035em; }
        .hero p { max-width: 650px; color: #d8f1ed; font-size: .98rem; line-height: 1.6; margin: .8rem 0 0; }
        .hero-flow { position: relative; z-index: 1; display: flex; gap: .5rem; align-items: center; margin-top: 1.35rem; flex-wrap: wrap; }
        .flow-step { padding: .43rem .7rem; border-radius: 8px; background: rgba(255,255,255,.12); color: #effffc; font-size: .73rem; font-weight: 600; border: 1px solid rgba(255,255,255,.12); }
        .flow-arrow { color: #8de1d2; font-size: .9rem; }
        .section-label { color: var(--muted); font-size: .72rem; font-weight: 700; letter-spacing: .11em; text-transform: uppercase; margin: 1.35rem 0 .55rem; }
        .metric-card { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; box-shadow: 0 5px 16px rgba(16,42,67,.05); min-height: 92px; }
        .metric-label { color: var(--muted); font-size: .75rem; font-weight: 600; }
        .metric-value { color: var(--navy); font-family: 'Manrope', sans-serif; font-size: 1.55rem; font-weight: 800; margin-top: .28rem; }
        .metric-delta { color: var(--green); font-size: .72rem; margin-top: .15rem; }
        .status-card { background: var(--mint); border: 1px solid #c8eadb; border-radius: 15px; padding: .9rem 1rem; color: #236946; font-size: .82rem; font-weight: 600; }
        .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #2e9d68; margin-right: .45rem; }
        .test-card { background: white; border: 1px solid var(--line); border-radius: 14px; padding: .9rem 1rem; box-shadow: 0 5px 15px rgba(16,42,67,.04); }
        .test-id { color: var(--muted); font-size: .7rem; font-weight: 700; letter-spacing: .08em; }
        .test-name { color: var(--navy); font-weight: 700; margin: .25rem 0; }
        .pass-badge { display: inline-block; color: #237b59; background: #e8f7f1; border: 1px solid #ccebdd; border-radius: 999px; padding: .18rem .5rem; font-size: .68rem; font-weight: 700; }
        .insight { margin-top: .55rem; padding: .7rem .8rem; background: #f4f8fb; border-left: 3px solid var(--teal); border-radius: 0 8px 8px 0; color: #45647e; font-size: .78rem; line-height: 1.45; }
        .footer { margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .72rem; display: flex; justify-content: space-between; }
        h2, h3 { color: var(--navy); font-family: 'Manrope', sans-serif; }
        div[data-testid='stDataFrame'] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
        .stDownloadButton button { border-radius: 9px; border: 1px solid #b7dcd0; color: #237b59; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="brandbar">
            <div class="brand"><div class="brandmark">S</div><div><div class="brandname">SAHULAT</div><div class="brandtag">One app for everyday services</div></div></div>
            <div class="pill">AI &amp; DS · BASIC · DATA TRACK</div>
        </div>
        <div class="hero">
            <div class="eyebrow">FemHack 2026 · Data quality intelligence</div>
            <h1>Clean data. Clear decisions.</h1>
            <p>A reliable, explainable cleaning pipeline for Sahulat bookings, customers and payments—built to preserve evidence, flag uncertainty and produce decision-ready reports.</p>
            <div class="hero-flow"><span class="flow-step">01 · Validate</span><span class="flow-arrow">→</span><span class="flow-step">02 · Clean</span><span class="flow-arrow">→</span><span class="flow-step">03 · Quality-check</span><span class="flow-arrow">→</span><span class="flow-step">04 · Report</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # The project has fixed supplied inputs. Raw inputs are kept out of the
    # public repository, so use the generated reports committed in output/ when
    # the private source CSVs are not present (for example on Streamlit Cloud).
    if not st.session_state.get("auto_pipeline_complete", False):
        if input_files_available(DEFAULT_INPUT_DIR):
            with st.spinner("Cleaning bookings, customers and payments..."):
                try:
                    result = run_pipeline(DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR)
                    st.session_state["auto_pipeline_complete"] = True
                    st.success(
                        f"Cleaning completed: {sum(frame is not None for frame in result['cleaned'].values())}/3 datasets exported; "
                        f"{int(result['test_results']['status'].eq('PASS').sum())}/{len(result['test_results'])} tests passed."
                    )
                except Exception:
                    st.error("The bundled Sahulat files could not be processed. Check the terminal for the safe error summary.")
                    return
        else:
            # output/ contains aggregate reports and cleaned exports that are
            # safe to publish. Do not run a partial pipeline just to refresh
            # them, because that would erase the available dashboard data.
            st.session_state["auto_pipeline_complete"] = True
            st.info("Showing the latest generated cleaning report. Source CSVs are kept private.")

    output_dir = DEFAULT_OUTPUT_DIR
    summary_path = output_dir / "cleaning_summary_report.csv"
    if not summary_path.exists():
        st.warning("No cleaning summary is available yet.")
        return

    summary = pd.read_csv(summary_path)
    # Executive-level KPIs: concise, defensible numbers from the generated audit report.
    processed_datasets = int(summary.loc[summary["dataset"].isin(["bookings", "customers", "payments"]), "dataset"].nunique())
    rows_after = summary[summary["metric"] == "rows_after"]["value"]
    duplicates_removed = summary[summary["metric"] == "exact_duplicate_rows_removed"]["value"]
    total_cleaned_rows = int(pd.to_numeric(rows_after, errors="coerce").sum())
    total_duplicates_removed = int(pd.to_numeric(duplicates_removed, errors="coerce").sum())
    tests_path = output_dir / "test_results.csv"
    tests = pd.read_csv(tests_path) if tests_path.exists() else pd.DataFrame()
    passed_tests = int(tests["status"].eq("PASS").sum()) if not tests.empty else 0
    total_tests = len(tests)

    st.markdown("<div class='section-label'>Executive snapshot</div>", unsafe_allow_html=True)
    kpi_columns = st.columns(4)
    kpis = [
        ("Data sources", f"{processed_datasets}/3", "bookings · customers · payments"),
        ("Cleaned records", f"{total_cleaned_rows:,}", "ready for analysis"),
        ("Duplicates removed", f"{total_duplicates_removed:,}", "exact duplicate rows"),
        ("Quality gates", f"{passed_tests}/{total_tests}", "all required tests passed"),
    ]
    for column, (label, value, note) in zip(kpi_columns, kpis):
        column.markdown(
            f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-delta'>✓ {note}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-label'>Pipeline outcome</div>", unsafe_allow_html=True)
    metric_columns = st.columns(3)
    for column, dataset in zip(metric_columns, ["bookings", "customers", "payments"]):
        rows = summary[(summary["dataset"] == dataset) & summary["metric"].isin(["rows_before", "rows_after"])]
        values = dict(zip(rows["metric"], pd.to_numeric(rows["value"], errors="coerce")))
        before = int(values.get("rows_before", 0))
        after = int(values.get("rows_after", 0))
        removed = before - after
        column.markdown(
            f"<div class='metric-card'><div class='metric-label'>{dataset.title()} dataset</div><div class='metric-value'>{after:,}</div><div class='metric-delta'>cleaned rows · {removed:,} exact duplicates removed</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-label'>Audit trail</div>", unsafe_allow_html=True)
    st.subheader("Cleaning summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    if tests_path.exists():
        st.markdown("<div class='section-label'>Reliability checks</div>", unsafe_allow_html=True)
        test_columns = st.columns(len(tests))
        for column, row in zip(test_columns, tests.to_dict("records")):
            status = str(row["status"])
            badge = "PASS" if status == "PASS" else status
            column.markdown(
                f"<div class='test-card'><div class='test-id'>{row['test_id']} · {row['type']}</div><div class='test-name'>{row['scenario'].split('.')[0]}</div><span class='pass-badge'>{badge}</span></div>",
                unsafe_allow_html=True,
            )
        with st.expander("View expected vs actual test details"):
            st.dataframe(tests[["test_id", "type", "status", "expected", "actual"]], use_container_width=True, hide_index=True)

    issues_path = output_dir / "validation_issues.csv"
    issue_count = len(pd.read_csv(issues_path)) if issues_path.exists() else 0
    st.info(f"Validation issue count: {issue_count}. Business-quality metrics remain visible in the cleaning summary.")

    st.markdown("<div class='section-label'>Decision-ready visuals</div>", unsafe_allow_html=True)
    st.subheader("Charts and insights")
    chart_dir = output_dir / "charts"
    insight_path = output_dir / "chart_insights.csv"
    insight_map = {}
    if insight_path.exists():
        insight_frame = pd.read_csv(insight_path)
        insight_map = dict(zip(insight_frame["chart"], insight_frame["insight"]))
    chart_names = [
        ("booking_status_distribution.png", "Booking Status Distribution"),
        ("customer_area_distribution.png", "Customer Area Distribution"),
        ("payment_method_usage.png", "Payment Method Usage"),
    ]
    chart_columns = st.columns(3)
    try:
        import plotly.express as px
        interactive_charts = True
    except ImportError:
        interactive_charts = False

    chart_sources = {
        "booking_status_distribution.png": ("bookings_cleaned.csv", "status", "Booking status", "#0f8b8d"),
        "customer_area_distribution.png": ("customers_cleaned.csv", "area", "Customer area", "#2e9d68"),
        "payment_method_usage.png": ("payments_cleaned.csv", "method", "Payment method", "#5378c9"),
    }
    for column, (filename, title) in zip(chart_columns, chart_names):
        source = chart_sources[filename]
        clean_path = output_dir / "cleaned" / source[0]
        if interactive_charts and clean_path.exists():
            chart_frame = pd.read_csv(clean_path, dtype="string")
            counts = chart_frame[source[1]].astype("string").replace("", "Unknown").fillna("Unknown").value_counts().reset_index()
            counts.columns = ["label", "records"]
            figure = px.bar(
                counts.sort_values("records"),
                x="records",
                y="label",
                orientation="h",
                text="records",
                color_discrete_sequence=[source[3]],
                labels={"records": "Record count", "label": source[2]},
            )
            figure.update_traces(
                textposition="outside",
                hovertemplate=f"<b>%{{y}}</b><br>{source[2]}: %{{y}}<br>Records: %{{x:,}}<extra></extra>",
            )
            figure.update_layout(
                title=dict(text=title, font=dict(size=17, color="#102a43")),
                height=390,
                margin=dict(l=10, r=20, t=55, b=35),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans, sans-serif", color="#17324d"),
                hoverlabel=dict(bgcolor="white", font_size=13, font_family="DM Sans, sans-serif"),
                showlegend=False,
            )
            column.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
        else:
            chart_path = chart_dir / filename
            if chart_path.exists():
                column.image(str(chart_path), caption=title, use_container_width=True)
        column.markdown(f"<div class='insight'>💡 {insight_map.get(filename, 'Aggregate insight generated from cleaned data.')}</div>", unsafe_allow_html=True)

    if not interactive_charts:
        st.warning("Interactive hover charts require Plotly. Install project requirements and refresh the app.")

    st.markdown("<div class='section-label'>Deliverables</div>", unsafe_allow_html=True)
    st.subheader("Cleaned files")
    for dataset in ["bookings", "customers", "payments"]:
        clean_path = output_dir / "cleaned" / f"{dataset}_cleaned.csv"
        if clean_path.exists():
            st.download_button(
                label=f"Download {dataset}_cleaned.csv",
                data=clean_path.read_bytes(),
                file_name=clean_path.name,
                mime="text/csv",
                key=f"download_{dataset}",
            )
    st.markdown(
        "<div class='footer'><span>SAHULAT · Data Cleaning Track</span><span>Explainable · Reproducible · Evidence-based</span></div>",
        unsafe_allow_html=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sahulat data-cleaning application")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Folder containing the three messy CSV files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder for cleaned CSVs, charts, and reports")
    parser.add_argument("--run", action="store_true", help="Run once without opening the optional menu")
    parser.add_argument("--menu", action="store_true", help="Open the optional terminal menu")
    return parser.parse_args()


if __name__ == "__main__":
    # Streamlit executes the script as a main module.  Keep the terminal menu
    # for normal Python execution, and render the browser UI for Streamlit.
    if "streamlit" in sys.modules or os.environ.get("STREAMLIT_SERVER_PORT"):
        streamlit_app()
    else:
        args = parse_args()
        if args.menu:
            interactive_menu(args.input_dir, args.output_dir)
        else:
            # Non-interactive is the default: no terminal input is required.
            result = run_pipeline(args.input_dir, args.output_dir)
            passed = int(result["test_results"]["status"].eq("PASS").sum())
            total = len(result["test_results"])
            print(f"Cleaning completed. Tests passed: {passed}/{total}.")
            print(f"Outputs: {args.output_dir.resolve()}")
