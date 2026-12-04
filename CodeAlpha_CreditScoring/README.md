# CodeAlpha_CreditScoring
**CodeAlpha Machine Learning Internship – Task 1: Credit Scoring Model**

Predicts an individual's **creditworthiness** (1 = good, 0 = likely default) from financial history.

## Pipeline
1. **Data** – 10,000-row synthetic credit dataset (`generate_data.py`; income, debt, payment history, utilisation, savings …, with ~3 % missing values).
   Real data can be used instead: `python credit_scoring.py --data your.csv --target your_target_column`.
2. **Feature engineering** (`features.py`) – debt-to-income, loan-to-income, savings-to-loan, delinquency score, credit-history ratio, high-utilisation flag, income per card.
3. **Preprocessing** – median/mode imputation, scaling, one-hot encoding inside a scikit-learn `Pipeline` (no data leakage).
4. **Models** – Logistic Regression, Decision Tree, Random Forest (+ RandomizedSearchCV tuning), Hist Gradient Boosting; class-imbalance handled with class weights.
5. **Evaluation** – 5-fold CV + held-out 20 % test set: Accuracy, **Precision, Recall, F1-Score, ROC-AUC**. The best model is picked by cross-validation, not by the test set.
6. **Explainability** – permutation feature importance; probability converted to a 300–850 credit score and band (`predict.py`).

## Run
```bash
pip install -r requirements.txt
python credit_scoring.py        # ~1.5 min: trains, evaluates, saves model + plots in models/ and outputs/
python predict.py               # score 3 example applicants
python predict.py --csv new_applicants.csv
```

## Results (test set, 2,000 applicants, threshold 0.5)
| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** (best by CV) | 0.828 | 0.745 | 0.893 | 0.748 | 0.814 | 0.828 |
| Random Forest | 0.812 | 0.792 | 0.852 | 0.874 | 0.863 | 0.811 |
| Random Forest (tuned) | 0.812 | 0.792 | 0.850 | 0.876 | 0.863 | 0.812 |
| Hist Gradient Boosting | 0.811 | 0.754 | 0.873 | 0.785 | 0.827 | 0.808 |
| Decision Tree | 0.750 | 0.699 | 0.857 | 0.716 | 0.780 | 0.748 |

Top drivers: late payments in the last 12 months, credit-history length, delinquency score, credit utilisation, debt-to-income.
Precision/recall are for the "creditworthy" class. Results are on **synthetic** data, so numbers will differ on real datasets.
See `outputs/` for ROC curves, confusion matrix and feature-importance plots.
