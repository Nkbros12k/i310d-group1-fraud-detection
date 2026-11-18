import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CSV = "credit_card_fraud_detection_2026.csv"
LEAKY = ["transaction_id", "customer_id", "card_id", "merchant_id", "fraud_type", "fraud_amount_lost", "transaction_datetime"]

df = pd.read_csv(CSV, parse_dates=["transaction_datetime"]).sort_values("transaction_datetime")
df["browser"] = df["browser"].fillna("None")
cut = df["transaction_datetime"].quantile(0.8)
train, test = df[df.transaction_datetime <= cut], df[df.transaction_datetime > cut]
y_tr, y_te = train["is_fraud"], test["is_fraud"]
X_tr, X_te = train.drop(columns=LEAKY + ["is_fraud"]), test.drop(columns=LEAKY + ["is_fraud"])
cat = X_tr.select_dtypes(include="object").columns.tolist() + [c for c in X_tr.columns if X_tr[c].dtype == "string" or str(X_tr[c].dtype) == "str"]
cat = sorted(set(cat))
num = [c for c in X_tr.columns if c not in cat]
print(f"train {len(train)} (fraud {y_tr.mean():.2%}) | test {len(test)} (fraud {y_te.mean():.2%}) | split at {cut}")

prep = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
spw = (y_tr == 0).sum() / (y_tr == 1).sum()
models = {
    "baseline (never fraud)": DummyClassifier(strategy="most_frequent"),
    "logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, scale_pos_weight=spw, eval_metric="aucpr"),
}
fitted = {}
for name, clf in models.items():
    pipe = Pipeline([("p", prep), ("m", clf)]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    score = pipe.predict_proba(X_te)[:, 1] if name != "baseline (never fraud)" else pred
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"\n== {name}\nacc {(pred == y_te).mean():.4f} prec {precision_score(y_te, pred, zero_division=0):.3f} rec {recall_score(y_te, pred):.3f} "
          f"f1 {f1_score(y_te, pred):.3f} PR-AUC {average_precision_score(y_te, score):.3f}\nTP {tp} FP {fp} FN {fn} TN {tn}")
    fitted[name] = pipe

best = fitted["xgboost"]
names = best["p"].get_feature_names_out()
imp = pd.Series(best["m"].feature_importances_, index=names).sort_values(ascending=False)
print("\nTop features (xgboost):\n", imp.head(10).round(3).to_string())

pred = best.predict(X_te)
audit = test.assign(pred=pred, age_band=pd.cut(test.customer_age, [0, 29, 44, 59, 120], labels=["<30", "30-44", "45-59", "60+"]))
for g in ["customer_gender", "age_band"]:
    rows = []
    for k, s in audit.groupby(g, observed=True):
        rows.append((k, len(s), s.pred.mean(), recall_score(s.is_fraud, s.pred, zero_division=0), ((s.pred == 1) & (s.is_fraud == 0)).sum() / max((s.is_fraud == 0).sum(), 1)))
    print(f"\nFairness by {g}: group, n, flag rate, recall, false-positive rate")
    for r in rows:
        print(f"  {r[0]}: {r[1]}, {r[2]:.3%}, {r[3]:.3f}, {r[4]:.3%}")
