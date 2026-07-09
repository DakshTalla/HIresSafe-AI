# HireSafe AI

A production-quality machine learning application that detects fraudulent
job postings from free-text and structured posting metadata, with
per-prediction explainability, prediction history, and PDF reporting.

## Features

- **Data pipeline** — loading, schema validation, cleaning, and feature
  engineering as discrete, testable stages.
- **Modeling** — TF-IDF text features + engineered structured features,
  trained with a class-balanced Random Forest (or Logistic Regression).
- **Explainability** — SHAP explains *why* a specific posting was flagged.
- **Persistence** — every prediction is stored in SQLite for audit history.
- **Reporting** — one-click PDF report generation via ReportLab.
- **Dashboard** — a Streamlit app for single predictions, batch CSV
  scanning, dataset insights, and history review.

## Project Structure

```
HireSafe-AI/
├── main.py                    # CLI entry point — runs the training pipeline
├── requirements.txt
├── data/
│   ├── raw/                   # fake_job_postings.csv (input dataset)
│   └── processed/             # (reserved for cached cleaned datasets)
├── models/                    # trained model + vectorizer artifacts (generated)
├── database/                  # SQLite database (generated)
├── reports/                   # generated PDF reports
├── src/
│   ├── config.py              # centralized paths & constants
│   ├── pipeline.py             # TrainingPipeline orchestrator
│   ├── data/                  # DataLoader, EDA
│   ├── preprocessing/         # DataValidator, DataCleaner
│   ├── features/              # FeatureEngineer, TextVectorizer (TF-IDF)
│   ├── models/                # ModelTrainer, ModelEvaluator, FraudPredictor
│   ├── explainability/        # SHAPExplainer
│   ├── database/              # DatabaseManager (SQLite)
│   ├── reports/                # PDFReportGenerator (ReportLab)
│   └── utils/                 # shared logger
└── app/
    ├── app.py                 # Streamlit dashboard entry point
    └── utils/                 # session state + cached-resource helpers
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**1. Train the model** (reads `data/raw/fake_job_postings.csv`, saves
artifacts to `models/`):

```bash
python main.py
```

**2. Launch the dashboard**:

```bash
streamlit run app/app.py
```

## Architecture Notes

- Every pipeline stage (load → validate → clean → engineer features →
  vectorize → train → evaluate → save) is a separate class with a single
  responsibility, orchestrated by `src/pipeline.py::TrainingPipeline`.
- `FraudPredictor` reuses the exact same cleaning/feature/vectorizer
  artifacts fitted during training, guaranteeing training/inference
  parity.
- The Streamlit app is a thin presentation layer — all business logic
  lives in `src/`, so the same pipeline could power a REST API or batch
  job with no changes to `src/`.
