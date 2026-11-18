# Credit card fraud detection, I 310D Group 1

Latest score (nikhil) - XGBoost, 85.5% accuracy, 0.082 precision, 0.588 recall, 0.145 F1

Using the Kaggle credit card fraud dataset from 2026 (100k transactions, about 2% fraud). I split by time, so the model trains on the earlier months and gets tested on the latest ones, and I compared a never-fraud baseline, logistic regression and XGBoost. Accuracy by itself doesn't mean much here since never flagging anything already gets 97.9%, so I'm mostly looking at recall and false alarms.

The CSV isn't in the repo, you can download it with `kaggle datasets download -d mohankrishnathalla/credit-card-fraud-detection-dataset-2026 --unzip` and drop it next to the script. Then `python fraud_model.py`.

Team: Nikhil, Vihaan, Vaideesh
