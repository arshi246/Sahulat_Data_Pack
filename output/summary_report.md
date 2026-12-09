# Sahulat Data Cleaning Summary

This report contains aggregate results only. Raw PII is not displayed.

## Chart insights

- Completed is the largest booking status group with 4,082 records (50.6% of the charted data).
- Korangi is the largest customer area group with 115 records (9.6% of the charted data).
- JazzCash is the largest payment method group with 880 records (17.3% of the charted data).

## Data Quality & Analytical Highlights

- Date parsing aligned to MM/DD/YYYY + ISO with a self-verifying temporal check (0 schedule inversions).
- Post-normalization deduplication unified Karachi area variants into 12 localities, merged city aliases ('Khi' -> 'Karachi'), and removed formatting-only duplicates.
- Placeholder sentinel prices (9,999,999 PKR) are flagged for KPI exclusion while high payment IQR/Z-score outliers are retained as verified fraud signals.

## Validation issues

Issue count: 0

- No validation issues were recorded.
