# Flipkart Customer Support CSAT Prediction — NLP & Machine Learning Capstone Project

**Role:** Individual Capstone Project

**Author:** S. Sivabalaji

**Domain:** E-Commerce Customer Experience | Natural Language Processing | Applied Machine Learning

---

## Executive Summary

High-volume e-commerce operations depend on fast, accurate support resolution to retain customers and protect brand trust. This project builds an end-to-end machine learning pipeline on historical Flipkart customer support ticket data to predict whether a customer will be **Satisfied** or **Not Satisfied** based on ticket metadata and post-interaction remarks.

By combining statistical hypothesis testing, structured feature engineering, text representation, class-imbalance handling, and hyperparameter-tuned classification models, the solution surfaces operational drivers of dissatisfaction and provides a serialized inference artifact ready for downstream integration.

---

## Business Objectives

* **Binary CSAT Classification:** Predict customer satisfaction (`CSAT >= 4` as *Satisfied* vs. `CSAT < 4` as *Not Satisfied*) from ticket attributes and customer feedback.
* **Root-Cause & Segment Diagnostics:** Quantify how operational dimensions—such as support channels, agent shifts, response latency, agent tenure, and issue sub-categories—correlate with satisfaction outcomes.
* **Proactive Ticket Intervention:** Flag high-risk interactions early so support leads can prioritize escalations, refine routing, and improve service quality.

---

## Dataset Overview

* **Text Input:** Free-form `Customer Remarks` capturing post-resolution sentiment and issue context.
* **Structured & Categorical Features:** `Channel Name`, `Agent Shift`, `Response Time`, `Tenure Bucket`, `Sub-category`, and related ticket metadata.
* **Target Variable:** Raw `CSAT Score` (1–5 scale) transformed into a binary classification target (*Satisfied* vs. *Not Satisfied*).

---

## Methodology & Technical Pipeline

### 1. Exploratory Data Analysis (EDA) & Statistical Testing

* Conducted univariate, bivariate, and multivariate visual analysis across **20+ charts** to examine score distributions, missingness, channel performance, and ticket volume patterns.
* Tested key operational hypotheses using non-parametric and correlation methods:
* **Kruskal-Wallis H-Test:** Evaluated satisfaction differences across categorical groups including issue `Sub-category` and `Agent Shift`.
* **Pearson Correlation:** Assessed linear relationships between continuous/numeric factors (such as `Response Time`) and satisfaction outcomes.



### 2. Data Cleaning & Feature Engineering

* Applied **Interquartile Range (IQR)** filtering to address extreme numeric outliers where appropriate.
* Encoded categorical variables, engineered domain features from ticket and timing attributes, and addressed target class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique).

### 3. NLP Representation & Dimensionality Reduction

* Normalized `Customer Remarks` via lowercasing, stopword removal, and lemmatization.
* Converted cleaned text into numerical features using **TF-IDF** vectorization.
* Applied **Chi-Square (`SelectKBest`)** feature selection and **Principal Component Analysis (PCA)** to manage high-dimensional sparse representations and reduce noise/redundancy.

### 4. Model Training, Tuning & Evaluation

Trained and tuned three classification architectures using **GridSearchCV**, prioritizing **F1 Score** as the primary metric alongside **Accuracy**, **Precision**, and **Recall** to balance false positives and false negatives under class imbalance:

| Model | Hyperparameter Tuning | Performance Summary |
| --- | --- | --- |
| **Logistic Regression** | GridSearchCV | Baseline linear performance (Moderate) |
| **Random Forest** | GridSearchCV | Strong non-linear ensemble performance (Good) |
| **XGBoost** *(Selected Final Model)* | GridSearchCV | **Best overall performer** (paired with TF-IDF, PCA, and SMOTE) |

---

## Deliverables & Repository Structure

The final XGBoost pipeline is serialized with `joblib` (`csat_prediction_model.pkl`) so new ticket payloads can be scored without retraining.

```text
project/
├── README.md
├── Flipkart_CSAT_EDA_and_Model.ipynb
├── csat_prediction_model.pkl
└── dataset.csv

```

---

## Future Enhancements

* **Model Serving API:** Wrap `csat_prediction_model.pkl` and preprocessing steps in a **Flask** (or FastAPI) REST endpoint for real-time and batch scoring.
* **Operational Dashboarding:** Connect predictions and risk segments to a live support monitoring dashboard for shift and queue leads.
* **Continuous Retraining Loop:** Capture verified post-ticket CSAT outcomes and drift metrics to schedule periodic model validation and retraining.
