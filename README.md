# Credit card fraud detection, I 310D Group 1

**Update 11/30 (nikhil):** retrained with a train/validation/test split by time and the cutoff tuned on validation (PR #1). Since 11/18, PR-AUC went 0.130 to 0.178 and false alarms dropped 2,728 to 1,456 at about the same recall, checked on held-out test months against a never-fraud baseline, and all 7 tests pass.

Using the 2026 Kaggle credit card fraud dataset (100k transactions, about 2% fraud) to compare a never-fraud baseline, logistic regression and XGBoost. Download it with `kaggle datasets download -d mohankrishnathalla/credit-card-fraud-detection-dataset-2026 --unzip`, put the CSV next to the script, then run `python fraud_model.py` and `python -m pytest -q`.

Team: Nikhil, Vihaan, Vaideesh
