# Sahulat Data Cleaning Flowchart

```mermaid
flowchart TD
    A[Run app.py or open Sahulat_Data_Cleaning.ipynb] --> B[Validate input files]
    B --> C{Files and required columns valid?}
    C -- No --> D[Record safe validation issue]
    D --> E[Continue with available datasets]
    C -- Yes --> F[Read as strings]
    F --> G[Remove exact duplicate rows]
    G --> H[Normalize labels and whitespace]
    H --> I[Parse dates explicitly]
    I --> J[Parse amounts and flag invalid values]
    J --> K[Flag duplicate keys and orphan references]
    K --> L[Export cleaned CSVs to output/cleaned]
    L --> M[Generate before/after summary metrics]
    M --> N[Generate three charts and insights]
    N --> O[Run Normal, Invalid, and Edge tests]
    O --> P[Write reports and finish]
    E --> P
```

The original files in `messy/` are read-only inputs for this workflow. All derived files are written to `output/`.
