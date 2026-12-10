# Sahulat Data Cleaning Summary

This report contains aggregate results only. Raw PII is not displayed.

## Chart insights

- Completed is the largest booking status group with 4,082 records (50.6% of the charted data).
- Korangi is the largest customer area group with 115 records (9.6% of the charted data).
- JazzCash is the largest payment method group with 880 records (17.3% of the charted data).

## Data Quality & Analytical Highlights

- Restored 2,764 booked_at timestamps and 2,887 scheduled_for dates using explicit MM/DD/YYYY + temporal consistency checks (0 remaining inversions).
- Unified customer city aliases ('Khi' -> 'Karachi': 30 rows) and Karachi area spellings (12 canonical areas), and removed 1 post-normalization duplicate (C00221) leaving 1,200 unique customers.
- Flagged 10 sentinel quoted prices (9,999,999 PKR) to prevent +272% mean distortion while preserving row integrity.
- Retained all 355 payment IQR outliers because 100% of fraud-flagged events represent real 3x-8x overcharges (PKR 1.32M exposure).

## Validation issues

Issue count: 0

- No validation issues were recorded.
