# Credit card fraud detection, I 310D Group 1

**Update 11/30 (nikhil):** retrained XGBoost with a train/validation/test split by time and the cutoff tuned on validation (PR #1), scored on held-out test months against a never-fraud baseline, all 7 tests pass.

| XGBoost on test months | 11/18 | 11/30 | Change |
|---|---|---|---|
| PR-AUC | 0.130 | 0.178 | +37% |
| Precision | 0.082 | 0.126 | +54% |
| F1 | 0.145 | 0.201 | +39% |
| False alarms | 2,728 | 1,456 | -47% |
| Recall | 0.588 | 0.501 | -15% |

All three models on the test months (XGBoost shown at both cutoffs):

![Model comparison on the test months](images/model_comparison.png)

Using the 2026 Kaggle credit card fraud dataset (100k transactions, about 2% fraud) to compare a never-fraud baseline, logistic regression and XGBoost. Download it with `kaggle datasets download -d mohankrishnathalla/credit-card-fraud-detection-dataset-2026 --unzip`, put the CSV next to the script, run `pip install -r requirements.txt` (Python 3.11+), then run `python fraud_model.py` and `python -m pytest -q`.

Team: Nikhil, Vihaan, Vaideesh
