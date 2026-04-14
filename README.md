# SepsiSense — ICU Sepsis Prediction

**DAB 304 · Group 8 · Humber College**

A machine learning system that predicts the likelihood of sepsis development during an ICU stay, trained on 94,444 ICU stay records derived from the MIMIC-IV clinical database.

---

## Team

| Name | Student ID |
|------|-----------|
| Manjunath Muthineni | 0878795 |
| Rajesh Thota | 0873782 |
| Geetha Siva Srinivas Gollapalli | 0876264 |
| Krishna Chaitanya Venuturumilli | 0874277 |

---

## Repository Structure

```
sepsis-prediction/
│
├── notebooks/
│   ├── data_cleaning/
│   │   └── data_cleaning.ipynb         # Load, integrity checks, missing values, imputation
│   ├── eda/
│   │   └── eda.ipynb                   # Univariate, bivariate, trivariate, correlation
│   ├── hypothesis_testing/
│   │   └── hypothesis_testing.ipynb    # 10 statistical hypothesis tests
│   └── machine_learning/
│       └── machine_learning.ipynb      # 7 models, evaluation, learning curves
│
├── app/                                # Flask web application
│   ├── app.py                          # Routes and prediction API
│   ├── model_training.py               # Train and save the CatBoost model
│   ├── requirements.txt
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   └── templates/
│       ├── base.html                   # Shared nav, CSS, fonts
│       ├── index.html                  # Landing page
│       ├── predict.html                # Sepsis risk predictor
│       ├── dashboard.html              # Model comparison charts
│       ├── hypotheses.html             # Hypothesis testing cards
│       └── about.html                  # Team and methodology
│
├── data/
│   ├── raw/
│   │   ├── sepsis_dataset.csv          # Main dataset (94,444 ICU stays)
│   │   └── sepsis_sample.csv           # Small sample for quick testing
│   └── schema/
│       └── sepsis_schema.csv           # Sepsis-3 raw schema reference
│
├── docs/
│   ├── project/
│   │   └── project_proposal.docx
│   ├── reports/
│   │   ├── eda_report.docx
│   │   ├── hypothesis_testing_report.docx
│   │   └── methodology.docx
│   └── dataset/
│       ├── data_dictionary.docx
│       └── dataset_construction_sql.docx
│
├── .gitignore
└── README.md
```

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.6908 | 0.5418 | 0.7283 | 0.6214 | 0.7706 |
| Random Forest | 0.7083 | 0.5634 | 0.7234 | 0.6334 | 0.7862 |
| Decision Tree | 0.6993 | 0.5578 | 0.6603 | 0.6047 | 0.7598 |
| KNN | 0.6965 | 0.5712 | 0.5166 | 0.5425 | 0.7181 |
| Naive Bayes | 0.4037 | 0.3673 | 0.9850 | 0.5351 | 0.7111 |
| Gradient Boosting | 0.7374 | 0.6585 | 0.5111 | 0.5755 | 0.7876 |
| **CatBoost** ✅ | **0.7400** | **0.6591** | **0.5251** | **0.5845** | **0.7921** |

CatBoost selected as the deployment model — highest ROC-AUC and best overall balance.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/your-username/sepsis-prediction.git
cd sepsis-prediction

# 2. Install dependencies
pip install -r app/requirements.txt

# 3. Train model (run once — creates sepsis_model.pkl inside app/)
cp data/raw/sepsis_dataset.csv app/
cd app
python model_training.py

# 4. Run the Flask app
python app.py
# → http://localhost:5000
```

---

## Web App Pages

| Route | Description |
|-------|-------------|
| `/` | Home — project overview and pipeline |
| `/predict` | Patient form with real-time sepsis probability |
| `/dashboard` | Interactive model comparison charts and confusion matrices |
| `/hypotheses` | All 10 hypothesis test results with filter |
| `/about` | Team, methodology timeline, tech stack |

---

## Notebooks

Each notebook is self-contained — run them independently in any order.

| Notebook | Contents |
|----------|----------|
| `data_cleaning` | Dataset loading, integrity checks, missing value analysis, adaptive imputation |
| `eda` | Univariate stats, bivariate comparisons, trivariate heatmaps, correlation matrix |
| `hypothesis_testing` | 9 Welch t-tests + 1 chi-square, all 10 null hypotheses rejected |
| `machine_learning` | Preprocessing pipeline, 7 classifiers, ROC curves, learning curves |

---

## Dataset

- **Source:** MIMIC-IV (PhysioNet) — requires credentialed access
- **Records:** 94,444 ICU stays · **Target:** `sepsis_label` (binary)
- **Split:** 80/20 stratified train/test · **Class ratio:** ~35% sepsis

---

## Tech Stack

Python 3.11 · Flask · CatBoost · scikit-learn · pandas · numpy · scipy · Chart.js

---

> ⚠️ **Clinical Disclaimer:** For educational purposes only (DAB 304, Humber College). Not for clinical use.
