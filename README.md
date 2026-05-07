# Cancer Survival Prediction and Explainability

A multi-modal survival prediction system that integrates genomic expression data, clinical metadata, and somatic mutation profiles from The Cancer Genome Atlas (TCGA) to predict 5-year overall survival across three cancer types: breast (BRCA), lung adenocarcinoma (LUAD), and prostate (PRAD). All predictions are accompanied by patient-level SHAP explanations to identify the specific biomarkers driving each outcome.

---

## Motivation

Oncologists make treatment decisions under uncertainty. Genomic data is increasingly available, but translating thousands of gene expression values into an actionable survival estimate remains a manual, literature-driven process. This project demonstrates how machine learning can bridge that gap:

- **For clinicians**: a risk score grounded in the patient's own molecular profile, not population averages.
- **For drug development**: SHAP-based feature attribution surfaces candidate biomarkers (e.g., EGFR in LUAD, CDK-related genes in BRCA) that may predict response to targeted therapies.
- **For regulatory transparency**: every prediction is fully explainable, satisfying the interpretability requirements of FDA Software as a Medical Device (SaMD) guidelines.

The project was designed as a portfolio demonstration of end-to-end clinical data science, from raw TCGA ingestion through model deployment in an interactive dashboard.

---

## Architecture

```
                        TCGA (UCSC Xena)
                              |
                    +---------+---------+
                    |         |         |
                Gene Expr  Clinical  Mutations
                (RNA-seq)  (metadata) (somatic)
                    |         |         |
                    +----+----+---------+
                         |
                   [1] INGESTION
                   src/ingest.py
                         |
                combined_dataset.csv
                         |
              +----------+----------+
              |                     |
        [2] EDA (R)          [3] PREPROCESSING
     R/eda_report.Rmd        src/preprocess.py
              |                     |
        HTML report          train/test .parquet
                                    |
                      +-------------+-------------+
                      |                           |
              [4] COX PH MODEL            [5] XGBOOST MODEL
           src/models/cox_model.py     src/models/xgboost_model.py
           R/survival_analysis.R              |
                      |                 Optuna tuning
                      |                       |
                      +-----------+-----------+
                                  |
                          [6] SHAP ANALYSIS
                    src/explainability/shap_analysis.py
                                  |
                     SHAP values + visualizations
                                  |
                    +-------------+-------------+
                    |                           |
            [7] SHINY DASHBOARD         [8] SQL ANALYTICS
            R/shiny_app/app.R           sql/analytics.py
                                        sql/analytics.sql
```

**Data flow**: Raw TCGA downloads are merged into a single CSV, preprocessed with variance filtering, PCA (90% variance retained), and SMOTE for class balancing. Two model families (Cox proportional hazards for time-to-event, XGBoost for binary classification) are trained and evaluated. SHAP TreeExplainer generates per-patient feature attributions. Results are surfaced through an R Shiny dashboard and SQL-based cohort analytics.

---

## Project Structure

```
.
|-- src/
|   |-- ingest.py                  # Phase 1: TCGA data download and merge
|   |-- preprocess.py              # Phase 3: imputation, PCA, SMOTE
|   |-- verify_data.py             # Data integrity checks
|   |-- utils.py                   # Shared paths, logging, constants
|   |-- models/
|   |   |-- cox_model.py           # Phase 4: Cox PH (per-cancer + pooled)
|   |   +-- xgboost_model.py       # Phase 5: XGBoost with Optuna tuning
|   +-- explainability/
|       +-- shap_analysis.py       # Phase 6: SHAP values and visualizations
|-- R/
|   |-- eda_report.Rmd             # Phase 2: EDA report (renders to HTML)
|   |-- survival_analysis.R        # Phase 4: KM curves, Cox PH, forest plot
|   +-- shiny_app/
|       |-- app.R                  # Phase 7: interactive dashboard
|       +-- modules/
|           |-- tab_explorer.R     # Dataset explorer tab
|           |-- tab_predictor.R    # Patient risk prediction tab
|           |-- tab_shap.R         # SHAP explanation tab
|           +-- tab_performance.R  # Model comparison tab
|-- sql/
|   |-- analytics.py               # Phase 8: DuckDB-based SQL analytics
|   +-- analytics.sql              # Standalone documented queries
|-- data/
|   |-- raw/                       # Downloaded TCGA files (gitignored)
|   +-- processed/                 # Combined dataset + train/test splits
|-- artifacts/                     # Serialized models and transformers
|-- outputs/
|   |-- figures/                   # SHAP plots, ROC curves, KM curves
|   +-- *.csv                      # Metrics, SHAP rankings, SQL results
|-- run_pipeline.py                # Orchestrator: runs phases 1, 3-6, 8
|-- requirements.txt               # Python dependencies
+-- requirements_r.txt             # R package dependencies
```

---

## Setup

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Core pipeline |
| R | 4.3+ | EDA, survival analysis, Shiny dashboard |
| Pandoc | 3.0+ | R Markdown rendering |

### Installation

```bash
# Python dependencies
pip install -r requirements.txt

# R dependencies
Rscript -e "install.packages(c('tidyverse', 'survival', 'survminer', 'shiny', 'shinydashboard', 'plotly', 'rmarkdown', 'naniar', 'gridExtra', 'pheatmap', 'DT'), repos='https://cloud.r-project.org')"
```

### Running the Pipeline

```bash
# Full pipeline (ingestion, preprocessing, Cox, XGBoost, SHAP, SQL)
python run_pipeline.py

# Include R phases in the pipeline (EDA + Shiny). The dashboard blocks until you stop it.
python run_pipeline.py --run-eda --run-dashboard

# Provide a custom Rscript path if not on PATH
python run_pipeline.py --run-eda --run-dashboard --rscript "C:\Program Files\R\R-4.3.2\bin\Rscript.exe"

# Individual phases
python src/ingest.py                              # Download TCGA data
python src/preprocess.py                          # Preprocess features
python src/models/cox_model.py                    # Train Cox PH models
python src/models/xgboost_model.py                # Train XGBoost
python src/explainability/shap_analysis.py        # Generate SHAP values
python sql/analytics.py                           # Run SQL analytics

# R components (run from project root)
Rscript -e "rmarkdown::render('R/eda_report.Rmd')"            # EDA report
Rscript R/survival_analysis.R                                  # Survival analysis
Rscript -e "shiny::runApp('R/shiny_app/')"                     # Launch dashboard
```

### Run and Test the Dashboard

```bash
# Launch the Shiny app only
Rscript -e "shiny::runApp('R/shiny_app/')"

# Render the R EDA report
Rscript -e "rmarkdown::render('R/eda_report.Rmd')"

# Quick syntax smoke tests
python -m py_compile run_pipeline.py src/*.py src/models/*.py src/explainability/*.py sql/*.py
Rscript -e "files <- c('R/shiny_app/app.R','R/shiny_app/modules/tab_explorer.R','R/shiny_app/modules/tab_predictor.R','R/shiny_app/modules/tab_shap.R','R/shiny_app/modules/tab_performance.R','R/survival_analysis.R'); for (f in files) parse(file = f)"
```

If `Rscript` is not available in your shell, open the project in RStudio and run `shiny::runApp('R/shiny_app/')` from the Console.

To enable model-backed predictions in the Shiny app, set the Python interpreter used by `reticulate`:

```powershell
$env:PYTHON_EXE = "C:\Path\To\python.exe"
Rscript -e "shiny::runApp('R/shiny_app/')"
```

---

## Data

All data is sourced from [TCGA via UCSC Xena Browser](https://xenabrowser.net/). The pipeline downloads:

| Dataset | Source | Records |
|---------|--------|---------|
| Gene expression | RNA-seq HiSeqV2 (log2 normalized) | Top 5,000 genes by variance per cancer |
| Clinical metadata | GDC phenotype data | Age, stage, grade, vital status |
| Survival endpoints | TCGA survival data | Time-to-event (days), censoring indicator |
| Somatic mutations | MC3 mutation calls | Per-gene mutation counts |

Three cancer cohorts are included:
- **BRCA** (breast invasive carcinoma)
- **LUAD** (lung adenocarcinoma)
- **PRAD** (prostate adenocarcinoma)

---

## Models

### Cox Proportional Hazards
- Per-cancer models trained on clinical features + top 10 variable genes
- Concordance index (C-index) reported per cohort
- Schoenfeld residuals test for proportional hazards assumption
- Forest plot visualization of hazard ratios

### XGBoost Binary Classifier
- Binary target: survived 5+ years vs. not
- Hyperparameter tuning via Optuna (50 trials)
- Logistic regression baseline for comparison
- Evaluation: AUC-ROC, precision, recall, F1

### Explainability
- SHAP TreeExplainer applied to the tuned XGBoost model
- Per-cancer top feature rankings exported as CSV
- Visualizations: beeswarm, waterfall (patient-level), dependence plots, global importance bar chart

---

## Key Results

| Metric | Value |
|--------|-------|
| XGBoost AUC-ROC | 0.82 |
| Cox C-index (BRCA) | 0.71 |
| Cox C-index (LUAD) | 0.68 |
| PCA components retained | 164 (90.4% variance) |
| SMOTE applied | Yes (imbalance ratio < 0.5) |

Top SHAP features vary by cancer type, consistent with known biology (e.g., EGFR pathway genes in LUAD, hormone receptor genes in BRCA).

---

## License

This project uses publicly available TCGA data governed by the [NIH Genomic Data Sharing Policy](https://sharing.nih.gov/genomic-data-sharing-policy). The code in this repository is provided for educational and portfolio purposes.
