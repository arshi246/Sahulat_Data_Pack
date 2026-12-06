# Sahulat Data Cleaning Track

## Project scope

This project cleans three synthetic Sahulat datasets and produces reliable descriptive outputs for the Saylani IT FemHack 2026 AI&DS Data Cleaning track.

The project uses no machine learning, predictive modeling, forecasting, or AI chatbot feature. It performs explainable data cleaning, validation, summaries, and charts only.

## Input files

Place the following files in `messy/`:

- `bookings_messy.csv`
- `customers_messy.csv`
- `payments_messy.csv`

The original files are not modified.

## Setup and run

Recommended project environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The dashboard uses Plotly so chart values appear on hover. On a fresh machine, install dependencies with `python -m pip install -r requirements.txt`.

```bash
python -m pip install -r requirements.txt
jupyter notebook Sahulat_Data_Cleaning.ipynb
```

The browser dashboard runs automatically from the bundled `messy/` folder; no CSV upload or path input is required:

```bash
streamlit run app.py
```

For a terminal-only run without entering any input:

```bash
python app.py
```

This command automatically loads and cleans the three CSV files, writes all outputs, and prints the test result. The optional terminal menu is available only when explicitly requested:

```bash
python app.py --menu
```

For a one-command verification run with explicit flags:

```bash
python app.py --run
```

The app accepts optional folders when demonstrating another CSV pack:

```bash
python app.py --run --input-dir messy --output-dir output
```

The notebook remains the detailed walkthrough, while `app.py` is the automatic Streamlit dashboard and terminal runner. Both use the same cleaning strategy and output structure.

Run the notebook cells from top to bottom when you want the line-by-line walkthrough. All derived outputs are written to `output/`.

## Cleaning steps

1. Validate file existence and required columns.
2. Read values as strings so IDs are not accidentally converted to numbers.
3. Remove exact duplicate rows on a working copy and record before/after counts.
4. Normalize whitespace, case, status labels, areas, and payment method labels.
5. Parse date and datetime columns into ISO format.
6. Parse numeric and text-form amounts.
7. Flag missing, non-numeric, and non-positive amount values.
8. Flag duplicate business keys and unmatched references.
9. Export cleaned CSV files, aggregate summaries, charts, and tests.

Non-identical duplicate IDs are flagged instead of being silently deleted because an automatic choice could remove valid information.

## Outputs

- `output/cleaned/bookings_cleaned.csv`
- `output/cleaned/customers_cleaned.csv`
- `output/cleaned/payments_cleaned.csv`
- `output/cleaning_summary_report.csv`
- `output/summary_report.md`
- `output/test_cases.md`
- `output/chart_insights.csv`
- `output/test_results.csv`
- `output/validation_issues.csv`
- `output/charts/booking_status_distribution.png`
- `output/charts/customer_area_distribution.png`
- `output/charts/payment_method_usage.png`

The customer export may contain the source customer columns because the hackathon requires cleaned CSV deliverables. Keep the output local and do not publish it without confirming the data-sharing rules.

## Charts

1. Booking Status Distribution
2. Customer Area Distribution
3. Payment Method Usage

Each chart includes a plain English title, axis labels, visible `N`, readable labels, and a one-line insight generated from the cleaned aggregate output.

## Error handling

Missing files, unreadable CSVs, missing required columns, empty files, invalid dates, and invalid amounts are handled through safe validation records. The pipeline does not print stack traces or raw exception messages.

## Test cases

The pipeline runs and records these required cases in `output/test_results.csv`:

| Test | Type | Coverage |
|---|---|---|
| T01 | Normal | All expected inputs produce non-empty cleaned datasets. |
| T02 | Invalid | Missing file and schema mismatch are handled without a crash. |
| T03 | Edge | Duplicate rows, mixed dates, missing values, text amounts, non-positive amounts, and empty filters are checked. |

The proposed checks are executed by the notebook. Actual PASS/FAIL results are recorded in both `output/test_results.csv` and the Markdown table in `output/test_cases.md`.

## Limitations

- Slash-formatted booking timestamps are interpreted with an explicit day-first rule for this Pakistan-focused synthetic project.
- Area normalization handles formatting differences; it does not prove that semantically different labels are the same location.
- Invalid amount values remain flagged and are not fabricated or imputed.
- Descriptive results show patterns in the supplied synthetic data; they do not establish causation or professional financial advice.

## AI tools declaration

AI assistance was used for code drafting, review, and documentation support. The submitted application itself contains no machine learning model, predictive feature, or AI chatbot.

## Main code file

`app.py` is the live application and `Sahulat_Data_Cleaning.ipynb` contains the complete walkthrough. Every code section has explanatory comments or Markdown so the logic can be defended in a viva. Private preparation material, including the master guide and presentation, is stored in the ignored `PRIVATE_HACKATHON/` folder.

Before the first commit or deployment, verify that no secret exists in the repository or its git history. The included `.env.example` contains placeholders only.
