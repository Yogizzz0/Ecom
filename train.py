"""
Trains six XGBoost models against the synthetic (or your real) customer table
and saves each as native XGBoost JSON, plus a metadata file describing the
exact feature order/encoding each model expects — app.py reads this at
serve time so the two files never drift apart.

Run:
    python train.py
"""
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_absolute_error, accuracy_score

from data_gen import generate

MODELS_DIR = "models"
import os
os.makedirs(MODELS_DIR, exist_ok=True)

df = generate()

TIER_MAP = {"Gold": 2, "Silver": 1, "Bronze": 0}
SAT_MAP = {"Unsatisfied": 0, "Neutral": 1, "Satisfied": 2}
ARM_MAP = {"control": 0, "treatment": 1}

df["tier_enc"] = df.membership_type.map(TIER_MAP)
df["sat_enc"] = df.satisfaction_level.map(SAT_MAP)
df["arm_enc"] = df.arm.map(ARM_MAP)
df["discount_enc"] = df.discount_applied.astype(int)

metadata = {}


def train_binary(name, features, target, label_names=("no", "yes")):
    X = df[features].values
    y = df[target].astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = xgb.XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    model.get_booster().save_model(f"{MODELS_DIR}/{name}.json")
    metadata[name] = {"type": "binary", "features": features, "labels": label_names, "test_auc": round(float(auc), 4)}
    print(f"[{name}] test AUC = {auc:.4f}")


def train_multiclass(name, features, target_col, class_names):
    X = df[features].values
    y = df[target_col].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = xgb.XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        objective="multi:softprob", num_class=len(class_names),
        eval_metric="mlogloss", random_state=42,
    )
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    model.get_booster().save_model(f"{MODELS_DIR}/{name}.json")
    metadata[name] = {"type": "multiclass", "features": features, "labels": class_names, "test_accuracy": round(float(acc), 4)}
    print(f"[{name}] test accuracy = {acc:.4f}")


def train_regression(name, features, target):
    X = df[features].values
    y = df[target].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.9, random_state=42,
    )
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    model.get_booster().save_model(f"{MODELS_DIR}/{name}.json")
    metadata[name] = {"type": "regression", "features": features, "test_mae": round(float(mae), 2)}
    print(f"[{name}] test MAE = {mae:.2f}")


# 1. Churn prediction
train_binary(
    "churn",
    features=["days_since_last_purchase", "sat_enc", "avg_rating", "discount_enc", "total_spend"],
    target="churned",
)

# 2. CLV (next 6-month spend, $)
train_regression(
    "clv",
    features=["total_spend", "items_purchased", "avg_rating", "tier_enc", "days_since_last_purchase"],
    target="clv_6mo",
)

# 3. A/B conversion probability
train_binary(
    "conversion",
    features=["tier_enc", "discount_enc", "arm_enc", "avg_rating"],
    target="converted",
)

# 4. Repeat purchase within 30 days
train_binary(
    "repeat_purchase",
    features=["days_since_last_purchase", "items_purchased", "sat_enc", "discount_enc"],
    target="repeat_purchase_30d",
)

# 5. Satisfaction level (3-class)
train_multiclass(
    "satisfaction",
    features=["total_spend", "avg_rating", "discount_enc", "days_since_last_purchase"],
    target_col="sat_enc",
    class_names=["Unsatisfied", "Neutral", "Satisfied"],
)

# 6. Behavioral segment assigner (distilled from KMeans clusters — see cluster.py)
from sklearn.cluster import KMeans
cluster_features = ["total_spend", "items_purchased", "avg_rating", "days_since_last_purchase"]
Xc = df[cluster_features].values
Xc_norm = (Xc - Xc.mean(axis=0)) / Xc.std(axis=0)
km = KMeans(n_clusters=3, random_state=7, n_init=10).fit(Xc_norm)
df["cluster"] = km.labels_
# relabel clusters by avg spend so 0=low-value..2=high-value consistently
order = df.groupby("cluster").total_spend.mean().sort_values().index
remap = {old: new for new, old in enumerate(order)}
df["cluster_ranked"] = df.cluster.map(remap)

train_multiclass(
    "segment",
    features=cluster_features,
    target_col="cluster_ranked",
    class_names=["Low-engagement / at-risk", "Steady mid-tier", "High-value loyalists"],
)

with open(f"{MODELS_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nAll models trained. Saved to models/*.json + models/metadata.json")
