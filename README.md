# Telco Customer Churn Prediction

CM2604 Machine Learning, Coursework Part 01
BSc (Hons) Artificial Intelligence and Data Science, Robert Gordon University / IIT

Author: M.W.P.D. Siriwardhana (RGU ID 2609984, IIT ID 20251389)

## Overview

This project predicts whether a telecom customer will churn (cancel their service) using binary classification. Three models are built and compared: K-Nearest Neighbours, Logistic Regression and Random Forest. Each model is trained in two experimental settings, a baseline with default hyperparameters and a tuned version optimised with grid search and 5-fold stratified cross-validation.

The project also includes an exploratory data analysis and an AI ethics review with a fairness audit across gender and senior-citizen groups.

## Dataset

Telco Customer Churn (IBM sample data), available on Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

- 7,043 customers and 21 attributes
- Demographics, account details, subscribed services and the target column `Churn`
- Imbalanced target: 73.5% No, 26.5% Yes

Place the file `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the `data/` folder.

## Repository Structure

```
CM2604-CW-Y2S1/
    data/
        WA_Fn-UseC_-Telco-Customer-Churn.csv
        results.csv
    01_EDA.ipynb
    02_Model_Training.ipynb
    03_AI_Ethics.ipynb
    requirements.txt
    README.md
    .gitignore
```

## Notebooks

Run the notebooks in this order. Notebook 3 loads the models saved by Notebook 2.

1. `01_EDA.ipynb` (Task 1): Exploratory data analysis. Checks data types, missing values and duplicates, the class distribution, numeric feature distributions, correlations and churn rates for every categorical feature.

2. `02_Model_Training.ipynb` (Task 2): Preprocessing, model training and evaluation. Cleans `TotalCharges`, drops `customerID`, performs a stratified 80/20 split, and applies one-hot encoding and standard scaling inside a scikit-learn Pipeline. Trains baseline and tuned versions of each model, compares them, and plots confusion matrices, ROC curves and feature importances. Saves the tuned models to `data/`.

3. `03_AI_Ethics.ipynb` (Task 3): AI ethics. Runs a fairness audit comparing recall and flag rates across gender and senior-citizen groups, tests retraining without the sensitive attributes, and documents ethical strategies for development and deployment.

## Setup

Requires Python 3.10 or later.

Create and activate a virtual environment, then install the dependencies:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (macOS / Linux)

pip install -r requirements.txt
```

Open the notebooks in Jupyter or PyCharm and run each one from top to bottom (Restart Kernel and Run All).

## Methodology

- Preprocessing: blank `TotalCharges` values (11 new customers with zero tenure) were filled with 0, the identifier was dropped, and the target was encoded as 1 and 0.
- Evaluation metric: F1-score for the churn class is the primary metric, supported by recall and ROC-AUC, because accuracy is misleading on imbalanced data.
- Tuning: GridSearchCV with 5-fold stratified cross-validation on the training set only. All preprocessing runs inside the pipeline to prevent data leakage.
- Reproducibility: all random processes use `random_state = 42`.

## Results

Test set of 1,409 customers.

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.762 | 0.554 | 0.532 | 0.543 | 0.777 |
| KNN | Tuned | 0.778 | 0.581 | 0.586 | 0.583 | 0.827 |
| Logistic Regression | Baseline | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 |
| Logistic Regression | Tuned | 0.742 | 0.510 | 0.786 | 0.618 | 0.841 |
| Random Forest | Baseline | 0.781 | 0.612 | 0.481 | 0.539 | 0.821 |
| Random Forest | Tuned | 0.761 | 0.533 | 0.797 | 0.639 | 0.842 |

The tuned Random Forest performed best (F1 0.639, recall 0.797, ROC-AUC 0.842). Balanced class weighting gave the largest improvement in recall for Logistic Regression and Random Forest.

## Key Findings

- Month-to-month contracts, short tenure, fibre optic internet, electronic check payment and no tech support are the strongest churn drivers.
- The models learned the same drivers that the exploratory analysis identified.
- The models treat genders consistently, but flag senior citizens more often than their real churn difference justifies.
- Removing `gender` and `SeniorCitizen` reduces F1 by less than 0.01, so these attributes can be excluded at deployment.

## Limitations and Future Work

- The dataset is a static sample with no time dimension.
- Results come from a single train/test split and a fixed 0.5 decision threshold.
- Future work: threshold tuning, gradient-boosting models, SHAP explanations, repeated cross-validation and fairness constraints.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, Jupyter Notebook, Git and GitHub.

## Acknowledgement

This coursework was completed under the Full AI category of GenAI use. Claude (Anthropic) was used to help structure the work, generate and debug code, and draft documentation. All code was run, checked and committed by the author.