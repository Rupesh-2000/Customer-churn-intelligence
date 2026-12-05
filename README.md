# Customer Churn Prediction & Retention Intelligence

An end-to-end Data Science, Machine Learning, SQL Analytics, and Business Intelligence platform built with Python, Scikit-learn, XGBoost, SHAP, SQLite/SQLAlchemy, Plotly, and Streamlit to predict telecom customer churn, quantify estimated monthly revenue at risk, explain risk drivers, and recommend targeted retention strategies.

---

## 1. Business Problem

In subscription-based telecommunications, acquiring a new customer is significantly more expensive than retaining an existing subscriber. Unmanaged customer churn directly erodes recurring monthly revenue (MRR).

This application enables analytics and retention teams to:
- Monitor historical churn patterns across contract types, tenure cohorts, internet services, and payment methods.
- Score customers with calibrated churn probabilities and configurable risk tiers (**Low**, **Medium**, **High Risk**).
- Quantify probabilistic **Estimated Monthly Revenue at Risk** (`Monthly Charges × Churn Probability`).
- Inspect **SHAP** global and per-customer feature explanations to understand *why* a subscriber is at risk.
- Prioritize retention interventions using data-driven customer segment playbooks.
- Upload new customer CSV batches and download scored predictions.

---

## 2. Dataset Information

- **Source**: IBM Telco Customer Churn Dataset ([Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- **Records**: 7,043 customers across 21 fields (`customerID`, demographics, subscribed services, billing/contract details, and `Churn`).
- **Observed Baseline Metrics**:
  - Overall Historical Churn Rate: **26.54%** (1,869 churned / 5,174 retained)
  - Average Monthly Charges: **$64.76** | Average Tenure: **32.4 months**
  - Month-to-Month Contract Churn Rate: **42.71%** (vs. **11.27%** 1-year and **2.83%** 2-year)

If automatic download is unavailable offline, see [`data/raw/DOWNLOAD_INSTRUCTIONS.md`](data/raw/DOWNLOAD_INSTRUCTIONS.md).

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.14 (compatible with Python 3.11+) |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn (`Pipeline`, `ColumnTransformer`), XGBoost, Joblib |
| Explainability | SHAP (`TreeExplainer` / `LinearExplainer`) with permutation & intrinsic fallbacks |
| Database | SQLite + SQLAlchemy (`schema.sql`, normalized 4-table relational model) |
| Visualization & UI | Streamlit (multi-page BI app), Plotly, Matplotlib, Seaborn |
| Testing | Pytest |

---

## 4. Project Architecture

```text
customer-churn-intelligence/
├── app.py                          # Streamlit home page & pipeline readiness console
├── config.py                       # Central paths, schema constants, & default thresholds
├── requirements.txt                # Project dependencies
├── .gitignore
├── README.md
│
├── data/
│   ├── raw/                        # Raw IBM Telco CSV + download instructions
│   └── processed/                  # Cleaned dataset output
│
├── database/
│   ├── schema.sql                  # Normalized 4-table SQLite schema (PKs & FKs)
│   ├── db.py                       # SQLAlchemy ingestion & analytical SQL queries
│   └── churn_intelligence.db       # Generated SQLite database
│
├── src/
│   ├── data_loader.py              # Safe CSV loading, download, & schema normalization
│   ├── data_cleaning.py            # Deterministic cleaning (dedup, TotalCharges coercion)
│   ├── feature_engineering.py      # Leakage-free domain features & ColumnTransformer
│   ├── eda.py                      # Churn breakdowns, Cramér's V, Plotly visualizations
│   ├── train.py                    # Stratified CV training, comparison, & Joblib export
│   ├── evaluation.py               # Classification metrics, ROC curves, selection logic
│   ├── predict.py                  # Batch/CSV churn probability & risk tier scoring
│   ├── explainability.py           # Global & local SHAP explanations + fallbacks
│   └── business_insights.py        # Revenue at risk & data-driven retention playbook
│
├── pages/
│   ├── 1_Executive_Overview.py     # KPIs, risk distribution, contract/tenure & segmentation
│   ├── 2_Churn_Analysis.py         # Multi-filter EDA, distributions, & feature associations
│   ├── 3_Customer_Risk.py          # Searchable risk table, SHAP local view, CSV upload
│   ├── 4_Model_Performance.py      # Model benchmarks, ROC curves, confusion matrix, SHAP
│   └── 5_Retention_Strategy.py     # Revenue at risk exposure & targeted retention actions
│
├── models/                         # Saved Joblib pipeline & training metadata JSON
├── reports/                        # Model comparison JSON, EDA summary, & Plotly HTMLs
├── tests/                          # Pytest unit & integration tests
└── utils/
    ├── helpers.py                  # Formatting, risk bucketing, revenue exposure, JSON I/O
    └── dashboard_ui.py             # Shared Streamlit UI components & caching
```

---

## 5. Model Evaluation Results

Models were trained on a stratified 80/20 split (`5,634` train / `1,409` test, `random_state=42`) with all preprocessing and scaling fit strictly on the training set. Class imbalance (~26.5% churn) was handled via `class_weight="balanced"` / `scale_pos_weight`.

| Model | ROC-AUC | Recall | Precision | F1-Score | Accuracy |
|---|---:|---:|---:|---:|---:|
| **XGBoost (Selected)** | **0.8438** | 0.7861 | 0.5288 | 0.6323 | 0.7573 |
| Logistic Regression | 0.8422 | **0.7888** | 0.5026 | 0.6139 | 0.7367 |
| Random Forest | 0.8416 | 0.7781 | 0.5399 | **0.6375** | 0.7651 |
| Gradient Boosting | 0.8436 | 0.5080 | **0.6667** | 0.5766 | **0.8020** |

**Why not Accuracy alone?** Gradient Boosting achieved the highest accuracy (`0.8020`) while missing nearly half of actual churners (`Recall = 0.5080`). Model selection uses a business-aligned composite score (`0.50 × ROC-AUC + 0.30 × Recall + 0.20 × F1-Score`), selecting **XGBoost** (5-fold CV ROC-AUC: `0.8452 ± 0.0097`).

---

## 6. Installation & Setup

```bash
# 1. Clone or open the project directory
cd customer-churn-intelligence

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 7. How to Run

1. **Train models, generate EDA reports, and initialize SQLite database**:
   ```bash
   python -m src.train
   ```
   *(Automatically downloads the IBM Telco dataset if not already in `data/raw/`, cleans the data, trains all models, saves `models/best_churn_model.joblib`, and populates `database/churn_intelligence.db`.)*

2. **Launch the Streamlit dashboard**:
   ```bash
   streamlit run app.py
   ```

3. **Run automated tests**:
   ```bash
   pytest -v
   ```

---

## 8. Dashboard Features

- **Adjustable Risk Thresholds**: Dynamically adjust Low/Medium/High churn probability cutoffs (default `<30%`, `30%–59%`, `>=60%`) in the sidebar.
- **Executive Overview**: Live SQLite KPIs, risk distribution, contract churn trends, tenure cohort comparison, and hierarchical customer segmentation.
- **Churn Analysis**: Interactive filters across Contract, Gender, Internet Service, Payment Method, Tenure, and Monthly Charges, plus Cramér's V association & Pearson correlations.
- **Customer Risk Prediction**: Searchable, sortable risk table; individual customer SHAP explanation charts; tailored per-customer retention actions; CSV batch upload with schema validation; and CSV export.
- **Model Performance**: Side-by-side metric table, overlaid ROC curves, confusion matrices, and global SHAP feature importance.
- **Retention Strategy**: Probabilistic monthly revenue-at-risk exposure (`MonthlyCharges × ChurnProbability`) and segment-level retention recommendations grounded in observed risk signals.

---

## 9. Screenshots (Placeholders)

- *Executive Overview*: `docs/screenshots/executive_overview.png` *(Add screenshot after launching `streamlit run app.py`)*
- *Customer Risk & SHAP Explainability*: `docs/screenshots/customer_risk_shap.png`
- *Model Performance & ROC Benchmarks*: `docs/screenshots/model_performance.png`
- *Retention Strategy & Revenue at Risk*: `docs/screenshots/retention_strategy.png`

---

## 10. Future Improvements

- Add probability calibration (`CalibratedClassifierCV`) comparison and lift/gain decile charts.
- Add an optional FastAPI REST inference endpoint alongside Streamlit for microservice scoring.
- Implement scheduled drift monitoring and automated model retraining alerts.
- Incorporate retention campaign uplift tracking (A/B test outcomes) into SQLite.
