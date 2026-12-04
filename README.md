# CivicPulse AI

**CivicPulse AI** is a civic problem detection, explainable NLP classification, risk scoring, and community analytics platform built with Python, Streamlit, Scikit-learn, Plotly, and SQLite.

The application provides two focused pages:
1. **Report a Problem** — Citizen-facing complaint reporting with automatic category prediction, confidence display, editable category confirmation/correction, severity & risk assessment, duplicate guard, and similar complaint lookup.
2. **Community Dashboard** — Database-driven analytics with synchronized Category, Area, Severity, Date Range, and Keyword filters, interactive Plotly charts, emerging hotspot indicators, and CSV export.

---

## Supported Civic Categories (20)

The trained ML classifier supports **19 civic categories**, plus **`Other / Unclassified`** as an out-of-distribution/uncertain fallback:

1. `Road / Pothole`
2. `Streetlight`
3. `Garbage / Waste`
4. `Waterlogging / Drainage`
5. `Water Supply`
6. `Traffic`
7. `Public Safety`
8. `Air Pollution`
9. `Noise Pollution`
10. `Sewage Problems`
11. `Electricity Problems`
12. `Public Infrastructure Damage`
13. `Public Transport`
14. `Stray Animals`
15. `Public Sanitation`
16. `Illegal Dumping`
17. `Park and Green Space Maintenance`
18. `Footpath / Pedestrian Issues`
19. `Construction Hazards`
20. `Other / Unclassified`

---

## Technical Architecture

- **NLP & Classification (`civicpulse/preprocessing.py`, `civicpulse/ml_pipeline.py`)**:
  - Unicode cleaning, contraction expansion, and corpus-driven fuzzy spelling correction (`DomainSpellNormalizer`) without hardcoded category overrides.
  - `FeatureUnion` combining **Word TF-IDF (1–2 n-grams)** and **Character `char_wb` TF-IDF (3–5 n-grams)**, L2 normalization, and balanced **Logistic Regression**.
  - Cosine-similarity out-of-distribution (OOD) gating to route non-civic/unsupported inputs to `Other / Unclassified`, while requesting user confirmation on low-confidence civic predictions.
- **Risk Scoring (`civicpulse/risk_engine.py`)**:
  - Calculates `0–100` risk scores (`Low`, `Medium`, `High`, `Critical`) strictly independently of ML confidence using category baseline, severity cues, safety exposure, similar reports, area recurrence, and temporal bursts.
- **Similarity & Hotspots (`civicpulse/similarity_engine.py`)**:
  - Surfaces related complaints, prevents accidental double-submission in the same area, and identifies emerging area-category hotspots.
- **Database (`civicpulse/database.py`)**:
  - Safe backward-compatible SQLite migrations preserving legacy complaint records and supporting parameterized `query_reports(...)` filtering for the Community Dashboard.
  - `civicpulse.db` is ignored in `.gitignore` to avoid committing local/personal complaint data.

---

## Project Structure

```text
CivicPulse-AI/
├── app.py                        # 2-page Streamlit app (Report a Problem, Community Dashboard)
├── civicpulse/
│   ├── taxonomy.py               # Unified 20-category taxonomy & domain metadata
│   ├── preprocessing.py          # Text cleaning, location normalization & spell normalizer
│   ├── ml_pipeline.py            # Word+Char TF-IDF + Logistic Regression + OOD gate + XAI
│   ├── risk_engine.py            # Multi-factor risk & severity calculator
│   ├── similarity_engine.py      # Similarity search, duplicate guard & hotspot detection
│   ├── database.py               # SQLite migrations & parameterized database filtering
│   ├── geo_utils.py              # Optional coordinate validation
│   └── ui_styles.py              # Civic-tech CSS & KPI card components
├── scripts/
│   ├── prepare_datasets.py       # Builds leak-free training_data.csv & evaluation_data.csv
│   └── evaluate_model.py         # Internal validation & held-out evaluation script
├── tests/
│   └── test_civicpulse.py        # Pytest suite
├── models/                       # Cached trained model & evaluation_report.json
├── training_data.csv             # 2,850 balanced training samples (19 categories x 150)
├── evaluation_data.csv           # 266 independent held-out evaluation samples (19 x 14)
├── requirements.txt
└── README.md
```

---

## Setup & Execution (Windows PowerShell)

1. **Activate the virtual environment**:

```powershell
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies**:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. **Run internal model evaluation (optional)**:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_model.py
```

4. **Run automated tests**:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

5. **Launch the Streamlit application**:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
