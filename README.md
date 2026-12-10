# Sahulat Data Cleaning & Risk Intelligence (FemHack 2026 · AIDS-B)

An explainable data cleaning, statistical profiling, and fraud/attrition risk dashboard built for three synthetic Sahulat Karachi service datasets (**Bookings**, **Customers**, **Payments**) under the **Saylani IT FemHack 2026 — AI&DS Basic Track (Individual)**.

- **Live Dashboard:** [https://sahulatdatapack.streamlit.app/](https://sahulatdatapack.streamlit.app/)
- **Author:** [Arsh Nisar](https://www.linkedin.com/in/arshi-n) *(LinkedIn)*
- **GitHub Repository:** [https://github.com/arshi246/Sahulat_Data_Pack](https://github.com/arshi246/Sahulat_Data_Pack)

---

## Key Upgrades & Forensic Data Quality Discoveries

1. **Date Format Forensic Fix (`MM/DD/YYYY` + ISO vs `dayfirst=True`):**
   - Cross-checking `bookings.booked_at` against `scheduled_for`, `booking_id` sequence, and `payments.paid_at` proved that numeric slash dates in the Sahulat pack use month-first (`MM/DD/YYYY`) alongside ISO `YYYY-MM-DD`.
   - Switching from `dayfirst=True` to explicit `dayfirst=False` restored **2,764 `booked_at`**, **2,887 `scheduled_for`**, **1,811 `paid_at`**, and **456 `signup_date`** records—eliminating **954 schedule inversions** (`0` remaining) and recovering Sahulat's genuine **May–August Karachi summer demand peak**.
2. **Post-Normalization Deduplication & Canonical Karachi Geography:**
   - Normalized whitespace, casing, hyphenation, and city/area aliases *before* final deduplication (`Khi -> Karachi` for 30 rows; `Gulshan E Iqbal -> Gulshan-E-Iqbal`, `Gulistan E Johar -> Gulistan-E-Johar`, `DHA`, `FB Area`, `PECHS`, `AI Assistant`).
   - Removed **60** exact duplicate bookings (`8,133 -> 8,073`) and **25** duplicate customers (`24` raw + `1` post-normalization duplicate `C00221`, leaving `1,200` unique customers across `12` exact areas).
3. **Outlier Governance — Sentinel Flagging vs Fraud Signal Retention:**
   - **Bookings `9,999,999` PKR (`10` rows):** Flagged as `sentinel_outlier` (`is_price_sentinel_outlier = True`) and excluded from descriptive averages without deleting rows—preventing a **+272% mean inflation** (`PKR 4,628 -> PKR 17,228`) while preserving linked real payments (e.g., `T000575 = PKR 1,260`).
   - **Payments High Outliers (`355` IQR / `106` `|Z| > 3`):** **Retained intentionally** and cross-verified against `bookings.quoted_price_pkr`: **100% of the 59 fraud-flagged payments** are real **3x, 5x, or 8x overcharges** (`PKR 1.32M` fraud volume; **26.0x fraud risk lift** on IQR outliers). Removing high payment outliers would erase fraud detection.
4. **Pure Streamlit UI (Zero HTML/CSS/JS) & Cloud-Safe Architecture:**
   - Built with strictly native `st.*` components + interactive Plotly charts in a Cobalt-Blue theme (`.streamlit/config.toml`) featuring a standalone Hero header, 4 executive KPI cards, **full single-page scrolling** AND **direct section navigation** (**Overview & Audit**, **Bookings**, **Customers**, **Payments & Fraud**, **Recommendations**, and **AI Assistant**), `@st.cache_data` caching, and an **English / Bilingual (EN + Roman Urdu)** toggle.
   - Includes a dedicated **Senior Data Scientist Recommendations & Action Plan** section quantifying how to protect **PKR 8.88M** in cancellations, block **PKR 1.05M** in 3x–8x overcharges, staff for the **+55% May–August summer rush**, and prevent form bugs.
   - Because `messy/` is private and excluded via `.gitignore`, `app.py` runs seamlessly from committed `output/` snapshots on Streamlit Cloud, includes an in-memory Dual-Mode sidebar CSV uploader (nothing uploaded is stored on disk or GitHub) with **Reset to Default Data**, **Reset All Filters & Cache**, and inline section **Reset** buttons, and executes the full raw-to-clean pipeline automatically when `messy/` exists locally.

---

## Project Structure

- `app.py` — Pure Streamlit interactive dashboard + CLI pipeline (`--run`, `--menu`)
- `analytics.py` — Descriptive statistics, conditional probabilities, outlier flags, and privacy-safe Groq Q&A helper
- `Sahulat_Data_Cleaning.ipynb` — Self-contained executable walkthrough notebook
- `.streamlit/config.toml` — Native Cobalt-Blue Streamlit theme configuration
- `output/` — Verified cleaned CSVs (`output/cleaned/`), audit summaries, charts, and test results (`T01`–`T03`)
- `FLOWCHART.md` — End-to-end architecture and cleaning workflow diagram
- `.env.example` — Blank environment placeholders (`GROQ_KEY_MODEL=` empty for user entry)

---

## Setup & Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run Streamlit Dashboard

```bash
streamlit run app.py
```

### Run Terminal Pipeline / Verification

```bash
python app.py --run
python app.py --menu
```

### Optional AI Data Analyst Configuration (Groq)

1. Copy `.env.example` to `.env` locally (never commit `.env`!).
2. Add your own Groq API key to `GROQ_KEY_MODEL=` (model defaults to `openai/gpt-oss-120b`).
3. On Streamlit Cloud, set `GROQ_KEY_MODEL` in **App Settings → Secrets**, or enter a temporary session key directly in the **AI Assistant** section.
4. **Privacy Guarantee:** Only aggregate metrics, probabilities, and audit counts are sent to Groq—raw customer PII (`full_name`, `email`, `phone`) is never transmitted.

---

## Cleaning Steps (9 Explainable Stages)

1. Validate file existence, readability, non-emptiness, and required columns with safe error IDs (no stack traces).
2. Read all columns as strings (`dtype="string"`) so IDs and leading zeros in phone numbers (`03XX-XXXXXXX`) are preserved.
3. Standardize whitespace, casing, status labels, payment methods, `Khi -> Karachi`, and 12 canonical Karachi areas.
4. Remove exact duplicate rows both before and after normalization; flag any non-identical duplicate keys.
5. Parse mixed dates (`MM/DD/YYYY` + ISO) into strict `YYYY-MM-DD` / `YYYY-MM-DD HH:MM:SS` with `0` invalid dates.
6. Parse numeric, currency-tagged (`PKR`, `Rs.`, commas), and English number-word amounts (`"one thousand"`).
7. Classify amount quality (`valid`, `missing`, `non_numeric`, `non_positive`, `sentinel_outlier`).
8. Compute IQR & Z-score outlier flags and cross-table integrity checks (`25` `C99999` orphan bookings flagged; `0` orphan payments).
9. Export cleaned CSVs, before/after summary CSV, charts with one-line insights, and real executed test results (`3/3 PASS`).

---

## Test Cases (`output/test_results.csv`)

| Test | Type | Coverage | Status |
|---|---|---|---|
| `T01` | Normal | All 3 expected datasets produce non-empty cleaned outputs | PASS |
| `T02` | Invalid | Missing file & schema mismatch handled safely without crash | PASS |
| `T03` | Edge | Duplicates, mixed dates, `9999999` sentinels, aliases, text amounts & empty filters | PASS |

---

## AI Tools Declaration

- AI assistance was used for code drafting, forensic statistical review, UI structuring, and documentation support.
- The **AI Assistant** section in `app.py` optionally connects to **Groq (`openai/gpt-oss-120b`)** using a **user-supplied API key** (`GROQ_KEY_MODEL`, kept blank in `.env.example`) strictly for privacy-safe Q&A over aggregated descriptive metrics; all data cleaning, anomaly flagging, and statistical calculations are 100% deterministic Python/Pandas logic.

---

## Author & Links

- **Author:** [Arsh Nisar](https://www.linkedin.com/in/arshi-n)
- **Live Dashboard:** [https://sahulatdatapack.streamlit.app/](https://sahulatdatapack.streamlit.app/)
- **GitHub Repository:** [https://github.com/arshi246/Sahulat_Data_Pack](https://github.com/arshi246/Sahulat_Data_Pack)
