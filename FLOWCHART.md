# Sahulat Data Cleaning & Analytics Flowchart

```mermaid
flowchart TD
    A[Launch app.py or Sahulat_Data_Cleaning.ipynb] --> B{Local messy/ CSVs present?}
    B -- Yes --> C[Validate files & required columns safely]
    C --> D{Schema & files valid?}
    D -- No --> E[Record safe error_id without crash]
    E --> F[Continue with valid datasets]
    D -- Yes --> G[Read CSVs as strings to protect IDs & phones]
    G --> H[Normalize whitespace, labels, city Khi->Karachi, 12 areas]
    H --> I[Deduplicate exact + post-normalization keys C00221]
    I --> J[Parse MM/DD/YYYY + ISO dates to standard YYYY-MM-DD]
    J --> K[Parse numeric, currency & word amounts; flag missing & <=0]
    K --> L[Flag 9,999,999 sentinels; retain & flag payment IQR/Z>3 outliers]
    L --> M[Flag cross-table orphan IDs & compute payment-to-quote ratios]
    M --> N[Export cleaned CSVs, summary reports, charts & T01-T03 tests]
    B -- No / Cloud Mode --> O[Load verified output/cleaned CSVs & reports]
    O --> P[Optional UI Demo Upload for live messy CSV testing]
    N --> Q[Pure Streamlit Dashboard: Single-Page Scroll + Section Nav + AI Q&A]
    P --> Q
    F --> N
```

Original files in `messy/` remain strictly read-only and excluded from GitHub (`output/` powers Cloud deployment).
