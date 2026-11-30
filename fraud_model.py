import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CSV = "credit_card_fraud_detection_2026.csv"
TARGET = "is_fraud"
TIME_COL = "transaction_datetime"
LEAKY = ["transaction_id", "customer_id", "card_id", "merchant_id", "fraud_type", "fraud_amount_lost", TIME_COL]
TRAIN_SHARE = 0.6
VAL_SHARE = 0.2
SEED = 42
BASELINE = "baseline (never fraud)"
DEFAULT_THRESHOLD = 0.5
TARGET_RECALL = 0.5
RARE_CATEGORY_MIN = 20
AGE_BINS = [0, 29, 44, 59, 120]
AGE_LABELS = ["<30", "30-44", "45-59", "60+"]
XGB_PARAMS = dict(n_estimators=600, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)


def load_data(path=CSV):
    df = pd.read_csv(path, parse_dates=[TIME_COL])
    df["browser"] = df["browser"].fillna("None")
    return df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)


def time_split(df):
    train_end = int(len(df) * TRAIN_SHARE)
    val_end = int(len(df) * (TRAIN_SHARE + VAL_SHARE))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def features(df):
    return df.drop(columns=LEAKY + [TARGET])


def build_models():
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "logistic regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "xgboost": XGBClassifier(**XGB_PARAMS, random_state=SEED, eval_metric="aucpr"),
    }


def fit(clf, train):
    X = features(train)
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = [c for c in X.columns if c not in cat]
    prep = ColumnTransformer([
        ("n", StandardScaler(), num),
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=RARE_CATEGORY_MIN), cat),
    ])
    return Pipeline([("p", prep), ("m", clf)]).fit(X, train[TARGET])


def scores(pipe, df):
    return pipe.predict_proba(features(df))[:, 1]


def best_f1_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def recall_target_threshold(y, score, target=TARGET_RECALL):
    _, recall, thresholds = precision_recall_curve(y, score)
    return float(thresholds[np.flatnonzero(recall[:-1] >= target)[-1]])


def evaluate(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float((pred == y).mean()),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, score),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def cost_view(test, pred):
    fraud = test[TARGET] == 1
    flagged = pred == 1
    return {
        "money caught": test.loc[fraud & flagged, "fraud_amount_lost"].sum(),
        "money missed": test.loc[fraud & ~flagged, "fraud_amount_lost"].sum(),
        "false alarms": int((~fraud & flagged).sum()),
        "legit money held by false alarms": test.loc[~fraud & flagged, "transaction_amount"].sum(),
    }


def fairness_audit(test, pred):
    audit = test.assign(pred=pred, age_band=pd.cut(test.customer_age, AGE_BINS, labels=AGE_LABELS))
    for group in ["customer_gender", "age_band"]:
        print(f"\nFairness by {group}: group, n, flag rate, recall, false-positive rate")
        for key, part in audit.groupby(group, observed=True):
            legit = part[TARGET] == 0
            rec = recall_score(part[TARGET], part.pred, zero_division=0)
            print(f"  {key}: {len(part)}, {part.pred.mean():.3%}, {rec:.3f}, {(part.pred[legit] == 1).mean():.3%}")


def print_metrics(name, threshold, m):
    print(f"\n== {name} (threshold {threshold:.3f})")
    print(f"acc {m['accuracy']:.4f} prec {m['precision']:.3f} rec {m['recall']:.3f} f1 {m['f1']:.3f} PR-AUC {m['pr_auc']:.3f}")
    print(f"TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}")


def run(df):
    train, val, test = time_split(df)
    for label, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{label} {len(part)} (fraud {part[TARGET].mean():.2%}) {part[TIME_COL].min()} to {part[TIME_COL].max()}")
    print("\nThresholds are picked on the validation months, test is only scored once.")
    results, fitted = {}, {}
    for name, clf in build_models().items():
        pipe = fit(clf, train)
        threshold = DEFAULT_THRESHOLD if name == BASELINE else best_f1_threshold(val[TARGET], scores(pipe, val))
        results[name] = evaluate(test[TARGET].to_numpy(), scores(pipe, test), threshold)
        fitted[name] = pipe
        print_metrics(name, threshold, results[name])
    return val, test, fitted, results


def report_setting(label, test, pipe, threshold):
    pred = (scores(pipe, test) >= threshold).astype(int)
    print_metrics(label, threshold, evaluate(test[TARGET].to_numpy(), scores(pipe, test), threshold))
    print("Cost view on the test months:")
    for key, value in cost_view(test, pred).items():
        print(f"  {key}: {value:,.2f}" if isinstance(value, float) else f"  {key}: {value:,}")
    fairness_audit(test, pred)


def report_final(val, test, pipe):
    names = pipe["p"].get_feature_names_out()
    importance = pd.Series(pipe["m"].feature_importances_, index=names).sort_values(ascending=False)
    print("\nTop features (xgboost):\n", importance.head(10).round(3).to_string())
    val_score = scores(pipe, val)
    report_setting("xgboost, best F1 setting", test, pipe, best_f1_threshold(val[TARGET], val_score))
    report_setting(f"xgboost, {TARGET_RECALL:.0%} recall setting", test, pipe, recall_target_threshold(val[TARGET], val_score))


def main():
    val, test, fitted, _ = run(load_data())
    report_final(val, test, fitted["xgboost"])


if __name__ == "__main__":
    main()
