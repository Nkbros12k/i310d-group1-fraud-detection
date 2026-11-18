# Detecting Credit Card Fraud With Fewer False Alarms

I 310D Group 1 final project (UT Austin, Fall 2026).

## Data
Kaggle "Credit Card Fraud Detection Dataset 2026" (mohankrishnathalla), 100k synthetic transactions, about 2% fraud.
The CSV is not committed. Download it with:

    kaggle datasets download -d mohankrishnathalla/credit-card-fraud-detection-dataset-2026 --unzip

and put `credit_card_fraud_detection_2026.csv` next to `fraud_model.py`.

## Method
- Time-based split: train on earlier months, test on the latest 20%.
- ID columns and the other target columns (`fraud_type`, `fraud_amount_lost`) dropped to avoid leakage.
- Class weights for imbalance, no resampling.
- Models: never-fraud baseline, logistic regression, XGBoost.
- Metrics: precision, recall, F1, PR-AUC, plus flag rate and recall by gender and age band (fairness check).

## Run
    pip install pandas scikit-learn xgboost
    python fraud_model.py

## Team
Nikhil Kadiyala, Vihaan Potluri, Vaideeshwar Sivasubramanian
