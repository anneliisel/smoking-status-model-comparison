# Predicting Smoking Status from Health Indicators

By Anneliise Larson

Can routine health-checkup measurements (body measurements, blood tests, vision and hearing, dental) predict whether someone smokes?

This project builds a **logistic regression classifier from scratch** (plain Python loops, no ML library) and compares it with scikit-learn's logistic regression, a Random Forest and Gradient Boosting. It checks how stable the comparison is with 5-fold cross-validation and asks whether the models' most important features are standing in for something that is not in the data.

Everything is in one notebook: [`Smoking_Status_Model_Comparison.ipynb`](Smoking_Status_Model_Comparison.ipynb) (outputs and charts are saved in the file, so it can be read on GitHub without running anything).

## Results

Held-out test set (3,000 people, 62% non-smokers, so always predicting "non-smoker" gets 0.62 accuracy):

| Model | Accuracy | ROC-AUC | 5-fold CV ROC-AUC |
|---|---|---|---|
| Logistic regression (from scratch) | 0.751 | 0.838 | not run (too slow) |
| Logistic regression (scikit-learn) | 0.772 | 0.866 | 0.868 |
| Random Forest | 0.797 | 0.873 | 0.880 |
| Gradient Boosting | 0.788 | 0.880 | 0.885 |

## Findings

- **Trees beat a linear model, but only slightly.** Gradient Boosting is about 0.01 to 0.02 ROC-AUC ahead of logistic regression, consistently across all 5 CV folds.
- **The from-scratch baseline is undertrained.** After 200 gradient-descent iterations its training cost is 0.513 versus 0.430 for scikit-learn's converged logistic regression. About two-thirds of its ROC-AUC gap to Gradient Boosting comes from that, not from the model type.
- **Height and hemoglobin are the top features for both tree models, and they probably act partly as a proxy for sex**, which this dataset does not record. A crude two-group split on just those two features (smoking rate 61% vs. 6% between the groups) recovers about three-quarters of the way from chance to the model's ROC-AUC. Within each group the model still has signal, but less (ROC-AUC 0.74 in the larger group).

Limitations: one train/test split, a fixed 0.5 threshold, untuned model settings, no external validation, and the sex-proxy groups are inferred rather than recorded. Predictive associations are not causal and this is not a diagnostic tool. The notebook discusses these in full.

## Data

The data comes from the Kaggle competition [binary-classification-of-smoking-status](https://www.kaggle.com/competitions/binary-classification-of-smoking-status/overview). It is not included in this repository: download it from Kaggle and put `train.csv` in the project folder, where the notebook reads it.

- 15,000 labeled people, 22 health measurements each, plus an `id` column and the binary `smoking` target.
- The columns match Kaggle's Playground Series S3E24, "Binary Prediction of Smoker Status using Bio-Signals".
- Only `train.csv` is needed. The unlabeled `test.csv` and `sample_submission.csv` that come with the download are not used.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# put train.csv in this folder, then:
jupyter notebook Smoking_Status_Model_Comparison.ipynb
```

Running every cell takes about a minute; most of that is the loop-based gradient descent. Results were produced with Python 3.12, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2 and seaborn 0.13.2. The split, the Random Forest and Gradient Boosting all use fixed seeds (`random_state=42`).
