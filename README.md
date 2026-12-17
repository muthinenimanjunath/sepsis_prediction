# SepsiSense: Predicting Sepsis Risk in the ICU

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![CatBoost](https://img.shields.io/badge/CatBoost-gradient%20boosting-yellow)
![BigQuery](https://img.shields.io/badge/SQL-BigQuery-4285F4)
![Flask](https://img.shields.io/badge/Flask-web%20app-green)

An end-to-end machine learning project that estimates the probability that an adult ICU stay
develops sepsis, using vital signs, lab values and admission details from **94,444 ICU stays** in the
MIMIC-IV clinical database. The project covers SQL dataset construction, cleaning, EDA, statistical
hypothesis testing, comparison of seven classifiers, recall-focused tuning, and a Flask app that
serves predictions with an adjustable decision threshold.

> ⚠️ Educational project (DAB 304, St. Clair College). Not a medical device and not for clinical use.

---

## Why this problem

Sepsis is one of the leading causes of death in ICUs, and every hour of delayed treatment raises
mortality. A screening model is useful only if it **catches most true cases**, so a missed sepsis
case (false negative) costs far more than a false alarm. That trade-off shaped how the models were
evaluated and which one was deployed.

## Results at a glance

**Baseline comparison** (80/20 stratified split, default 0.5 threshold, ~35% positive class):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Logistic Regression | 0.691 | 0.542 | 0.728 | 0.621 | 0.771 |
| Random Forest | 0.708 | 0.563 | 0.723 | 0.633 | 0.786 |
| Decision Tree | 0.699 | 0.558 | 0.660 | 0.605 | 0.760 |
| KNN | 0.697 | 0.571 | 0.517 | 0.543 | 0.718 |
| Naive Bayes | 0.404 | 0.367 | 0.985 | 0.535 | 0.711 |
| Gradient Boosting | 0.737 | 0.659 | 0.511 | 0.576 | 0.788 |
| **CatBoost** | **0.740** | **0.659** | 0.525 | 0.585 | **0.792** |

**Key takeaways**

- **CatBoost ranks patients best** (highest ROC-AUC, 0.792), but at the default threshold it misses
  about half of sepsis cases (recall 0.53). That's not acceptable for a screening tool.
- **Recall-focused tuning:** a Random Forest tuned with `RandomizedSearchCV` (scoring = recall)
  reached **recall 0.775** (ROC-AUC 0.764). Lowering the decision threshold to 0.3 on a tuned
  Extra Trees model pushed recall to **0.955**, at the cost of precision (0.41).
- **Deployment choice:** the web app serves a class-balanced Random Forest and lets the user **set
  the decision threshold**, which makes the sensitivity/false-alarm trade-off explicit, not hidden.
- **Hypothesis testing:** 10 tests at α = 0.05 (a likelihood-ratio test on all predictors,
  8 Welch t-tests and 1 chi-square test). All 10 null hypotheses were rejected: age, heart rate,
  MAP, respiratory rate, lactate, creatinine, WBC, platelets and ICU type are all significantly
  associated with sepsis.

## Pipeline

```
MIMIC-IV (BigQuery) ──SQL──▶ stay-level dataset ──▶ cleaning & imputation ──▶ EDA
        ──▶ hypothesis tests ──▶ 7 classifiers ──▶ recall tuning + thresholds ──▶ Flask app
```

| Stage | Where | What happens |
|-------|-------|--------------|
| Dataset construction | [`sql/build_sepsis_dataset.sql`](sql/build_sepsis_dataset.sql) | Adult ICU cohort; vitals and labs aggregated per stay (mean/max/min); Sepsis-3 label from `mimiciv_derived.sepsis3` |
| Cleaning | [`notebooks/data_cleaning`](notebooks/data_cleaning/data_cleaning.ipynb) | Integrity checks, missingness analysis, adaptive imputation |
| EDA | [`notebooks/eda`](notebooks/eda/eda.ipynb) | Univariate, bivariate and trivariate analysis; correlation |
| Statistics | [`notebooks/hypothesis_testing`](notebooks/hypothesis_testing/hypothesis_testing.ipynb) | 10 hypothesis tests |
| Modelling | [`notebooks/machine_learning`](notebooks/machine_learning/) | Preprocessing pipeline, 7 models, ROC and learning curves, recall tuning, threshold analysis |
| Deployment | [`app/`](app/) | Flask app: risk predictor, model dashboard, hypothesis results |

## Limitations and next steps

- **Temporal leakage risk:** features are aggregated over the *whole* ICU stay, so some
  measurements may come from after sepsis onset. A real early-warning model should only use data
  from before onset (for example, the first 6 to 24 hours of the stay).
- **Single-centre data:** MIMIC-IV comes from one hospital system (Beth Israel Deaconess), so the
  results may not generalize to other hospitals.
- **Next steps:** calibration (reliability curves), SHAP explanations per prediction, and a
  time-windowed version of the dataset.

## Run it yourself

The dataset can't be shared (see [Data access](#data-access)), so you first need to rebuild it.

```bash
git clone https://github.com/muthinenimanjunath/sepsis_prediction.git
cd sepsis_prediction
pip install -r app/requirements.txt

# 1. Build data/raw/sepsis_dataset.csv with sql/build_sepsis_dataset.sql (see data/raw/README.md)
# 2. Train the model (writes app/sepsis_model_rf.pkl)
cd app
python model_training.py
# 3. Start the app
python app.py          # http://localhost:5000
```

| Route | Page |
|-------|------|
| `/` | Project overview |
| `/predict` | Patient form, then sepsis probability with an adjustable threshold |
| `/dashboard` | Model comparison charts and confusion matrices |
| `/hypotheses` | Results of all 10 hypothesis tests |
| `/about` | Team, methodology, tech stack |

## Data access

- **Source:** [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/) on PhysioNet (credentialed access)
- **Unit of analysis:** one row per adult ICU stay, 94,444 stays, target `sepsis_label` (Sepsis-3)
- MIMIC-IV data, including derived extracts, can't be redistributed under the PhysioNet data use
  agreement, so it isn't stored here. [`data/raw/README.md`](data/raw/README.md) explains how
  to rebuild it, and [`data/schema/sepsis_schema.csv`](data/schema/sepsis_schema.csv) documents
  every column.

## Repository structure

```
sepsis_prediction/
├── sql/build_sepsis_dataset.sql     # BigQuery pipeline that builds the dataset
├── notebooks/
│   ├── data_cleaning/               # Integrity checks, missing values, imputation
│   ├── eda/                         # Exploratory analysis
│   ├── hypothesis_testing/          # 10 statistical tests
│   └── machine_learning/            # Model comparison, tuning, thresholds
├── app/                             # Flask app (app.py, backend.py, model_training.py, templates/)
├── data/
│   ├── raw/README.md                # How to rebuild the (non-shareable) dataset
│   └── schema/sepsis_schema.csv     # Column definitions
└── docs/                            # Proposal, methodology, EDA and hypothesis-testing reports
```

## Tech stack

Python · pandas · NumPy · SciPy · scikit-learn · CatBoost · SQL (Google BigQuery) · Flask · Chart.js

## Team

Group project for DAB 304 at St. Clair College by Manjunath Muthineni, Rajesh Thota,
Geetha Siva Srinivas Gollapalli and Krishna Chaitanya Venuturumilli.

**My contributions:** correlation analysis, the Random Forest and Gradient Boosting models, and
hypothesis tests 4–6 (MAP, lactate and respiratory rate).
