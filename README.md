# Telco Customer Churn Prediction & Retention Dashboard

An end-to-end machine learning and analytics application that predicts customer churn probability, explains individual risk drivers using SHAP, segments subscribers into actionable personas, and provides an interactive Streamlit web interface for single-customer and batch CSV scoring.

## Key Results & Business Insights
* **Model Performance:** Trained and evaluated Logistic Regression and Random Forest classifiers with 5-fold stratified cross-validation. Selected **Random Forest** (`CV ROC-AUC: 0.847`, `Test ROC-AUC: 0.841`, `Class 1 Recall: 0.78`, `F1-Score: 0.64`) to maximize churn detection while minimizing false-positive retention costs.
* **Top Churn Drivers (Statistical Testing & SHAP):** `Contract` type (`Cramér's V = 0.41`) and `tenure` (`Cohen's d = 0.80`) are the strongest churn predictors, followed by `InternetService` (Fiber optic), `OnlineSecurity`, and `PaymentMethod` (Electronic check).
* **Customer Segmentation (K-Means, k=4):** Clustered subscribers into 4 actionable groups—from high-risk new month-to-month fiber subscribers to low-risk long-tenure two-year contract loyalists—paired with targeted retention actions.

## Project Structure
```text
churn-project/
├── app.py                  # Interactive Streamlit dashboard (single & batch prediction)
├── requirements.txt        # Pinned Python dependencies for reproducibility
├── README.md               # Project documentation
├── data/
│   └── sample_customers.csv # 500-row sample dataset for cloud demo
├── models/
│   ├── churn_model.joblib  # Saved preprocessing + Random Forest pipeline
│   └── segmenter.joblib    # Saved K-Means customer segmentation pipeline
├── notebooks/              # Step-by-step SQL, EDA, stats, modeling, SHAP, and clustering notebooks
└── src/                    # Reusable modular Python scripts (clean, stats_tests, model, explain, segment)

# Customer Churn Analyzer

A Streamlit app that scores customer churn risk, groups customers into segments, and explains each prediction. Upload a customer CSV, get results.

## What it does
- Validates and cleans uploaded data, with a data-quality report
- Predicts churn probability (Random Forest) with an adjustable risk threshold
- Segments customers into 4 groups with K-Means
- Explains each prediction with SHAP
- Stores scored results in SQLite and exports a CSV

## Results (held-out test set, 1,409 customers)
- ROC-AUC: 0.84 | Recall on churners: 0.79 | Precision: 0.52
- Statistical tests (SciPy chi-square, Welch t-test) confirmed contract type and tenure as the strongest links to churn

## Tech stack
Python, Pandas, NumPy, SQLite, SciPy, Scikit-learn, SHAP, Matplotlib, Seaborn, Streamlit

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Required input schema
19 columns from the IBM Telco dataset (tenure, Contract, MonthlyCharges, TotalCharges, InternetService, ...). Missing columns trigger a clear error.

## Limitations
- Trained on one public telecom dataset, so it only works on this schema
- SHAP shows what the model uses, not what causes churn
- Not tested on real company data

## Data
IBM Telco Customer Churn (public, available on Kaggle). Download it to `data/` to rerun the notebooks.
