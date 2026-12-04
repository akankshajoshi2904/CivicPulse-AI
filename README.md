# CivicPulse AI

**CivicPulse AI** is an intelligent civic problem detection, explainable NLP classification, risk scoring, and community analytics platform built with Python, Streamlit, Scikit-learn, Plotly, and SQLite.

Citizens describe local problems in plain language; CivicPulse AI automatically classifies the complaint across an expanded 20-category civic taxonomy, explains why the prediction was made, flags low-confidence or unrelated inputs for review instead of guessing blindly, computes a multi-factor risk score independent of model confidence, finds related complaints, and identifies emerging area hotspots.

---

## Key Capabilities

- **Expanded 20-Category Civic Taxonomy**:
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
  20. `Other / Unclassified` (confidence & out-of-distribution fallback)

- **Hybrid NLP Pipeline & Unseen Complaint Handling**:
  - Unicode cleaning, contraction expansion, and corpus-driven fuzzy spelling normalization (`DomainSpellNormalizer`) that fixes noisy typos (e.g., `pathhole` -> `pothole`) without hardcoded category rules.
  - `FeatureUnion` combining **Word TF-IDF (1–2 n-grams)** and **Character `char_wb` TF-IDF (3–5 n-grams)** with L2 normalization and balanced **Logistic Regression**.
  - **Cosine-similarity out-of-distribution (OOD) gating** and confidence thresholds so non-civic or ambiguous text is routed to `Other / Unclassified` and flagged for user confirmation/correction rather than forced into an incorrect category.

- **Explainable AI (XAI)**:
  - Displays predicted category, probability confidence, confidence badge (`High`, `Moderate`, `Low / Needs Review`), top-3 candidate probabilities, actual Logistic Regression feature weight contributions, and nearest historical pattern agreement.

- **Multi-Factor Risk & Severity Engine** (`0–100` score -> `Low`, `Medium`, `High`, `Critical`):
  - Strictly decoupled from ML confidence.
  - Combines category hazard baseline, critical/moderate severity indicators in text, public safety / vulnerable-context exposure, similar report density, area recurrence, and 48-hour / 7-day temporal bursts.

- **Smart Similarity, Duplicate Guard & Hotspot Detection**:
  - Word + char-ngram cosine similarity to surface related prior reports while filtering unrelated complaints.
  - Duplicate submission guard prevents accidental double-clicks in the same normalized area.
  - Hotspot engine classifies recurring area clusters as `Emerging Signal`, `Active Hotspot Candidate`, or `Confirmed High-Frequency Cluster` with explicit advisories distinguishing community signals from confirmed emergencies.

- **Community Analytics Dashboard & Honest Spatial Handling**:
  - Interactive Plotly charts (category distribution, severity donut, area breakdown, time trends, treemap) updated dynamically by Area, Category, Severity, Date Range, and Keyword filters, plus CSV export.
  - Interactive GPS scatter map renders automatically when users attach verified coordinates, and explicitly notes when coordinates are unavailable for text-only addresses (never inventing coordinates).

- **Backward-Compatible SQLite Persistence**:
  - Safe schema migration (`ALTER TABLE`) preserves all pre-existing complaint records while adding confidence, review status, user-correction tracking, risk breakdown JSON, and optional coordinates.

---

## Project Structure

```text
CivicPulse-AI/
├── app.py                        # Streamlit multi-page UI (Report, Dashboard, ML Insights)
├── civicpulse/
│   ├── __init__.py
│   ├── taxonomy.py               # 20-category taxonomy & domain metadata
│   ├── preprocessing.py          # Text cleaning, location normalization & spell normalizer
│   ├── ml_pipeline.py            # TF-IDF FeatureUnion + Logistic Regression + OOD gate + XAI
│   ├── risk_engine.py            # Multi-factor risk & severity calculator
│   ├── similarity_engine.py      # Similarity search, duplicate guard & hotspot detection
│   ├── database.py               # SQLite migrations & safe CRUD
│   ├── geo_utils.py              # Optional coordinate validation & spatial split
│   └── ui_styles.py              # Clean civic-tech CSS & KPI card components
├── scripts/
│   ├── prepare_datasets.py       # Builds leak-free training_data.csv & evaluation_data.csv
│   └── evaluate_model.py         # Reproducible validation & held-out evaluation runner
├── tests/
│   └── test_civicpulse.py        # Pytest suite covering ML, OOD, risk, similarity, DB, geo
├── models/                       # Cached trained model & evaluation_report.json
├── training_data.csv             # 2,850 balanced training samples (19 categories x 150)
├── evaluation_data.csv           # 266 independent held-out evaluation samples (19 x 14)
├── civicpulse.db                 # SQLite database (existing records preserved)
├── requirements.txt
└── README.md
```

---

## Setup & Execution (Windows PowerShell)

1. **Create and activate a virtual environment** (if not already present):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies**:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. **Run model training and evaluation** (optional — the app also loads/trains automatically):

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

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.
