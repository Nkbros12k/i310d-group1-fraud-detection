# Credit card fraud detection, I 310D Group 1

// Update 11/30 (nikhil): retrained with a train/validation/test time split and the cutoff tuned on validation, see PR #1 (https://github.com/Nkbros12k/i310d-group1-fraud-detection/pull/1), Vihaan and Vaideesh take a look when you can. Since 11/18, PR-AUC went 0.130 to 0.178 and false alarms went 2,728 to 1,456 at about the same recall (0.588 to 0.501). Checked with PR-AUC, precision, recall, F1 and the confusion matrix on held-out test months against a never-fraud baseline, and all 7 pytest tests pass.

Latest score (nikhil) - XGBoost, 97.2% accuracy, 0.267 precision, 0.204 recall, 0.231 F1, 0.178 PR-AUC (best F1 setting). At the 50% recall setting it's 0.126 precision, 0.501 recall, 1,456 false alarms.

Using the Kaggle credit card fraud dataset from 2026 (100k transactions, about 2% fraud). I split by time into three parts now, training on January to early August, a validation chunk from August to October 20, and the test months from October 20 to the end of December, so the model never sees anything from after the months it's scored on. Accuracy by itself doesn't mean much here since never flagging anything already gets 97.9%, so I'm mostly looking at precision, recall and false alarms.

The big change from the first version is the cutoff for flagging something as fraud. Before it was just 0.5, now the cutoff gets picked on the validation months and the test months only get scored once at the end, so the test numbers aren't tuned on. I report two cutoffs for XGBoost, one that gets the best F1 and one that catches half the fraud. At about the same recall as the old model (50% vs 59%) the false alarms went from 2,728 down to 1,456, and PR-AUC went from 0.130 to 0.178, so the model ranks fraud better too and not just because of a different cutoff. The script also prints how much fraud money gets caught or missed and the flag rates by gender and age band.

The CSV isn't in the repo, you can download it with `kaggle datasets download -d mohankrishnathalla/credit-card-fraud-detection-dataset-2026 --unzip` and drop it next to the script. Then `python fraud_model.py`. Tests run with `python -m pytest -q`, most of them use small made-up data so they work without the CSV, and the full data one skips if the CSV isn't there.

Team: Nikhil, Vihaan, Vaideesh
