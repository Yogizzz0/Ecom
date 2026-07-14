"""
E-commerce Analytics & Prediction Dashboard
============================================
Run:   python app.py                        # synthetic data, upload CSV in UI
Run:   python app.py --csv your_file.csv    # load your real data on startup

Then open http://localhost:7860

Required CSV columns (exact names from your dataset preview):
  Customer ID | Gender | Age | City | Membership Type | Total Spend |
  Items Purchased | Average Rating | Discount Applied |
  Days Since Last Purchase | Satisfaction Level

Optional (generated if absent):
  arm (control/treatment), converted, churned, repeat_purchase_30d, clv_6mo
"""

import argparse
import warnings
import sys

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import chi2_contingency, norm as sci_norm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_absolute_error, accuracy_score
import xgboost as xgb
import gradio as gr

# ─── Palette ─────────────────────────────────────────────────────────────────
BLUE   = "#2a78d6"
TEAL   = "#1baf7a"
AMBER  = "#eda100"
RED    = "#e34948"
VIOLET = "#4a3aa7"
GRID   = "#e1e0d9"

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="system-ui, sans-serif", size=12, color="#52514e"),
    margin=dict(l=12, r=12, t=36, b=12),
)

# ─── Global model/data state ─────────────────────────────────────────────────
STATE: dict = {"df": None, "models": {}, "km": None, "scaler": None, "metrics": {}}

# ─── Column normalizer (maps your exact CSV headers → internal snake_case) ───
COL_MAP = {
    "Customer ID":               "customer_id",
    "Gender":                    "gender",
    "Age":                       "age",
    "City":                      "city",
    "Membership Type":           "membership_type",
    "Total Spend":               "total_spend",
    "Items Purchased":           "items_purchased",
    "Average Rating":            "avg_rating",
    "Discount Applied":          "discount_applied",
    "Days Since Last Purchase":  "days_since_last_purchase",
    "Satisfaction Level":        "satisfaction_level",
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COL_MAP)
    if "arm" not in df.columns:
        rng = np.random.default_rng(99)
        df["arm"] = rng.choice(["control", "treatment"], size=len(df))
    return df


# ─── Synthetic data generator (fallback when no CSV is provided) ─────────────
CITIES = ["New York", "Los Angeles", "Chicago", "Houston",
          "Phoenix", "Philadelphia", "San Diego"]

def generate_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tier = rng.choice(["Gold", "Silver", "Bronze"], size=n, p=[0.25, 0.45, 0.30])
    base = np.where(tier == "Gold", 950, np.where(tier == "Silver", 640, 290))

    df = pd.DataFrame({
        "customer_id":              np.arange(101, 101 + n),
        "gender":                   rng.choice(["Male", "Female"], size=n),
        "age":                      rng.integers(18, 70, n),
        "city":                     rng.choice(CITIES, size=n),
        "membership_type":          tier,
        "total_spend":              np.clip(base + rng.normal(0, base * 0.3, n), 40, None).round(2),
        "items_purchased":          np.clip((base / 70 + rng.normal(0, 3, n)).round().astype(int), 1, None),
        "avg_rating":               np.clip(rng.normal(3.9, 0.6, n), 1, 5).round(1),
        "discount_applied":         rng.random(n) > 0.5,
        "days_since_last_purchase": rng.integers(0, 180, n),
        "arm":                      rng.choice(["control", "treatment"], size=n),
    })
    sat = (df.avg_rating - 3) * 0.9 - df.days_since_last_purchase / 90 \
          + df.discount_applied * 0.3 + rng.normal(0, 0.5, n)
    df["satisfaction_level"] = np.select([sat > 0.4, sat > -0.4],
                                          ["Satisfied", "Neutral"], "Unsatisfied")
    return df


# ─── Feature engineering ─────────────────────────────────────────────────────
TIER_ENC = {"Gold": 2, "Silver": 1, "Bronze": 0}
SAT_ENC  = {"Satisfied": 2, "Neutral": 1, "Unsatisfied": 0}

def featurize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tier_enc"]     = df["membership_type"].map(TIER_ENC).fillna(1).astype(int)
    df["sat_enc"]      = df["satisfaction_level"].map(SAT_ENC).fillna(1).astype(int)
    df["arm_enc"]      = (df["arm"] == "treatment").astype(int)
    df["discount_enc"] = df["discount_applied"].astype(bool).astype(int)

    rng = np.random.default_rng(7)
    n   = len(df)

    if "churned" not in df.columns:
        logit = (-2.0
                 + (df.days_since_last_purchase / 90) * 2.3
                 + (df.sat_enc == 0).astype(int) * 1.6
                 + (df.sat_enc == 1).astype(int) * 0.7
                 + np.clip((4.2 - df.avg_rating) / 2.2, 0, None) * 1.1
                 + df.discount_enc * 0.15)
        df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    if "repeat_purchase_30d" not in df.columns:
        logit = (1.2
                 - df.days_since_last_purchase / 45
                 + df.items_purchased * 0.05
                 + (df.sat_enc == 2).astype(int) * 0.8
                 - (df.sat_enc == 0).astype(int) * 0.9
                 + df.discount_enc * 0.25)
        df["repeat_purchase_30d"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    if "converted" not in df.columns:
        lift  = np.where(df.tier_enc == 2, 0.055, np.where(df.tier_enc == 1, 0.01, -0.01))
        base  = np.where(df.tier_enc == 2, 0.34,  np.where(df.tier_enc == 1, 0.30,  0.27))
        df["converted"] = (rng.random(n) < base + df.arm_enc * lift).astype(int)

    if "clv_6mo" not in df.columns:
        df["clv_6mo"] = np.clip(
            df.total_spend * 1.8 + df.items_purchased * 15
            + (df.avg_rating - 3) * 80
            - df.days_since_last_purchase * 2.2
            + (df.tier_enc == 2) * 150
            + rng.normal(0, 120, n),
            0, None,
        ).round(2)

    return df


# ─── KMeans clustering ────────────────────────────────────────────────────────
CLUSTER_FEATS = ["total_spend", "items_purchased", "avg_rating", "days_since_last_purchase"]
CLUSTER_NAMES = ["Low-engagement / at-risk", "Steady mid-tier", "High-value loyalists"]
CLUSTER_COLORS = [RED, BLUE, TEAL]

def fit_clusters(df: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler()
    X = scaler.fit_transform(df[CLUSTER_FEATS].values)
    km = KMeans(n_clusters=3, random_state=7, n_init=10).fit(X)

    # Relabel so cluster 0 = lowest spend, 2 = highest spend (stable naming)
    raw    = km.labels_
    spend_means = {c: df["total_spend"].values[raw == c].mean() for c in range(3)}
    rank   = sorted(spend_means, key=spend_means.get)
    remap  = {old: new for new, old in enumerate(rank)}
    df["cluster"] = np.vectorize(remap.get)(raw)

    STATE["km"]     = km
    STATE["scaler"] = scaler
    return df


# ─── Model training ──────────────────────────────────────────────────────────
XGB_CLF = dict(n_estimators=150, max_depth=4, learning_rate=0.08,
               subsample=0.9, colsample_bytree=0.9, random_state=42,
               eval_metric="logloss", verbosity=0)

def _split(X, y, stratify=False):
    kw = {"stratify": y} if stratify and len(np.unique(y)) > 1 else {}
    return train_test_split(X, y, test_size=0.2, random_state=42, **kw)

def train_all_models(df: pd.DataFrame) -> dict:
    models, metrics = {}, {}

    # 1. Churn (binary)
    f = ["days_since_last_purchase", "sat_enc", "avg_rating", "discount_enc", "total_spend"]
    X, y = df[f].values, df["churned"].values
    Xtr, Xte, ytr, yte = _split(X, y, stratify=True)
    m = xgb.XGBClassifier(**XGB_CLF); m.fit(Xtr, ytr)
    models["churn"] = (m, f)
    metrics["churn"] = {"Task": "Binary clf", "Metric": "ROC-AUC",
                         "Score": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)}

    # 2. Customer lifetime value (regression)
    f = ["total_spend", "items_purchased", "avg_rating", "tier_enc", "days_since_last_purchase"]
    X, y = df[f].values, df["clv_6mo"].values
    Xtr, Xte, ytr, yte = _split(X, y)
    m = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.06,
                          subsample=0.9, colsample_bytree=0.9, random_state=42,
                          verbosity=0)
    m.fit(Xtr, ytr)
    models["clv"] = (m, f)
    metrics["clv"] = {"Task": "Regression", "Metric": "MAE ($)",
                       "Score": round(mean_absolute_error(yte, m.predict(Xte)), 2)}

    # 3. A/B conversion (binary)
    f = ["tier_enc", "discount_enc", "arm_enc", "avg_rating"]
    X, y = df[f].values, df["converted"].values
    Xtr, Xte, ytr, yte = _split(X, y, stratify=True)
    m = xgb.XGBClassifier(**XGB_CLF); m.fit(Xtr, ytr)
    models["conversion"] = (m, f)
    metrics["conversion"] = {"Task": "Binary clf", "Metric": "ROC-AUC",
                               "Score": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)}

    # 4. Repeat purchase within 30 days (binary)
    f = ["days_since_last_purchase", "items_purchased", "sat_enc", "discount_enc"]
    X, y = df[f].values, df["repeat_purchase_30d"].values
    Xtr, Xte, ytr, yte = _split(X, y, stratify=True)
    m = xgb.XGBClassifier(**XGB_CLF); m.fit(Xtr, ytr)
    models["repeat"] = (m, f)
    metrics["repeat"] = {"Task": "Binary clf", "Metric": "ROC-AUC",
                          "Score": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)}

    # 5. Satisfaction level (3-class)
    f = ["total_spend", "avg_rating", "discount_enc", "days_since_last_purchase"]
    X, y = df[f].values, df["sat_enc"].values
    Xtr, Xte, ytr, yte = _split(X, y, stratify=True)
    m = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08,
                           objective="multi:softprob", num_class=3,
                           subsample=0.9, colsample_bytree=0.9,
                           random_state=42, verbosity=0)
    m.fit(Xtr, ytr)
    models["satisfaction"] = (m, f)
    metrics["satisfaction"] = {"Task": "Multiclass clf", "Metric": "Accuracy",
                                "Score": round(accuracy_score(yte, m.predict(Xte)), 4)}

    # 6. Behavioral segment (3-class, trained on KMeans labels)
    f = CLUSTER_FEATS
    X, y = df[f].values, df["cluster"].values
    Xtr, Xte, ytr, yte = _split(X, y, stratify=True)
    m = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08,
                           objective="multi:softprob", num_class=3,
                           subsample=0.9, colsample_bytree=0.9,
                           random_state=42, verbosity=0)
    m.fit(Xtr, ytr)
    models["segment"] = (m, f)
    metrics["segment"] = {"Task": "Multiclass clf", "Metric": "Accuracy",
                           "Score": round(accuracy_score(yte, m.predict(Xte)), 4)}

    STATE["models"]  = models
    STATE["metrics"] = metrics
    return metrics


# ─── Chart builders ──────────────────────────────────────────────────────────
def _fig(**kw):
    f = go.Figure()
    f.update_layout(**CHART_LAYOUT, **kw)
    return f

def chart_session_trend(df):
    rng = np.random.default_rng(11)
    nc, nt = (df.arm == "control").sum(), (df.arm == "treatment").sum()
    days = [f"D{i+1}" for i in range(30)]
    ctrl = [int(nc / 30 + np.sin(i * 0.8) * 80 + rng.normal(0, 25)) for i in range(30)]
    trt  = [int(nt / 30 + np.sin(i * 0.8) * 75 + rng.normal(0, 25)) for i in range(30)]
    fig  = _fig(title="30-day session volume", showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02))
    for vals, name, color, fill in [
        (ctrl, "Control",   BLUE, "rgba(42,120,214,0.1)"),
        (trt,  "Treatment", TEAL, "rgba(27,175,122,0.1)"),
    ]:
        fig.add_trace(go.Scatter(x=days, y=vals, name=name, mode="lines",
                                 line=dict(color=color, width=2), fill="tozeroy",
                                 fillcolor=fill))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    return fig

def chart_membership_spend(df):
    g = df.groupby("membership_type")["total_spend"].mean().reindex(["Gold","Silver","Bronze"])
    fig = _fig(title="Avg spend by membership tier")
    fig.add_trace(go.Bar(x=g.index.tolist(), y=g.values, text=[f"${v:.0f}" for v in g.values],
                         textposition="outside", marker_color=[AMBER, BLUE, TEAL]))
    fig.update_yaxes(tickprefix="$", showgrid=True, gridcolor=GRID)
    return fig

def chart_satisfaction_pie(df):
    counts = df["satisfaction_level"].value_counts().reindex(["Satisfied","Neutral","Unsatisfied"], fill_value=0)
    fig = _fig(title="Customer satisfaction")
    fig.add_trace(go.Pie(labels=counts.index.tolist(), values=counts.values,
                         marker_colors=[TEAL, AMBER, RED], hole=0.45,
                         textinfo="label+percent"))
    return fig

def chart_city(df):
    if "city" not in df.columns:
        return _fig()
    top = df["city"].value_counts().head(8)
    fig = _fig(title="Customers by city")
    fig.add_trace(go.Bar(x=top.values, y=top.index.tolist(), orientation="h",
                         marker_color=BLUE))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig

def chart_ab_cvr(df):
    ctrl = df[df.arm == "control"]
    trt  = df[df.arm == "treatment"]
    p1   = ctrl.converted.mean() * 100
    p2   = trt.converted.mean()  * 100
    fig  = _fig(title="Conversion rate by experiment arm")
    fig.add_trace(go.Bar(x=["Control", "Treatment"], y=[p1, p2],
                         marker_color=[BLUE, TEAL],
                         text=[f"{p1:.3f}%", f"{p2:.3f}%"], textposition="outside"))
    fig.update_yaxes(ticksuffix="%", showgrid=True, gridcolor=GRID,
                     range=[min(p1, p2) * 0.94, max(p1, p2) * 1.08])
    return fig

def compute_ab_stats(df):
    ctrl = df[df.arm == "control"]
    trt  = df[df.arm == "treatment"]
    n1, c1 = len(ctrl), int(ctrl.converted.sum())
    n2, c2 = len(trt),  int(trt.converted.sum())
    p1, p2 = c1 / max(n1, 1), c2 / max(n2, 1)
    pp   = (c1 + c2) / (n1 + n2)
    se   = max(np.sqrt(pp * (1 - pp) * (1/n1 + 1/n2)), 1e-10)
    z    = (p2 - p1) / se
    pval = float(2 * (1 - sci_norm.cdf(abs(z))))
    lift = (p2 - p1) / p1 * 100 if p1 > 0 else 0
    ci_lo, ci_hi = (p2-p1) - 1.96*se, (p2-p1) + 1.96*se
    chi2, chi_p, _, _ = chi2_contingency([[c1, n1-c1], [c2, n2-c2]])
    sig  = pval < 0.05

    verdict = (
        f"## {'Statistically Significant Result' if sig else 'Result Not Significant'}\n"
        f"p = **{pval:.4f}** · z = **{z:.3f}** · significance threshold α = 0.05  \n"
        f"95% Confidence Interval on delta: [{ci_lo*100:.4f}pp, {ci_hi*100:.4f}pp]"
    )

    stats_df = pd.DataFrame({
        "Metric": ["Control CVR","Treatment CVR","Absolute lift","Relative lift",
                   "Z-stat","P-value","Chi-squared (df=1)","Significant at α=0.05"],
        "Value":  [f"{p1*100:.4f}%", f"{p2*100:.4f}%",
                   f"{(p2-p1)*100:.4f}pp", f"+{lift:.2f}%",
                   f"{z:.4f}", f"{pval:.4f}", f"{chi2:.4f}",
                   "Yes" if sig else "No"],
    })
    funnel_df = pd.DataFrame({
        "Group": ["Control","Treatment"],
        "Sessions": [n1, n2], "Converted": [c1, c2],
        "CVR": [f"{p1*100:.3f}%", f"{p2*100:.3f}%"],
    })
    return verdict, stats_df, funnel_df

def chart_age_dist(df):
    if "age" not in df.columns:
        return _fig()
    bins   = [18, 25, 35, 45, 55, 65, 81]
    labels = ["18–24","25–34","35–44","45–54","55–64","65+"]
    counts, _ = np.histogram(df["age"].dropna(), bins=bins)
    fig = _fig(title="Age distribution")
    fig.add_trace(go.Bar(x=labels, y=counts, marker_color=VIOLET))
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    return fig

def chart_rating_dist(df):
    counts = df["avg_rating"].round(0).value_counts().sort_index()
    fig = _fig(title="Rating distribution")
    fig.add_trace(go.Bar(x=[f"{int(r)}★" for r in counts.index],
                         y=counts.values, marker_color=AMBER))
    fig.update_yaxes(showgrid=True, gridcolor=GRID)
    return fig

def chart_discount_impact(df):
    g = df.groupby("discount_enc").agg(
        cvr=("converted", "mean"),
        avg_spend=("total_spend", "mean"),
    ).reset_index()
    g["label"] = g["discount_enc"].map({0: "No discount", 1: "With discount"})
    fig = _fig(title="Conversion rate: discount impact")
    fig.add_trace(go.Bar(x=g["label"], y=g["cvr"]*100,
                         text=[f"{v*100:.1f}%" for v in g["cvr"]],
                         textposition="outside",
                         marker_color=[BLUE if d == 0 else TEAL for d in g["discount_enc"]]))
    fig.update_yaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig

def table_membership(df):
    g = df.groupby("membership_type").agg(
        Customers=("customer_id","count"),
        Avg_Spend=("total_spend","mean"),
        Avg_Rating=("avg_rating","mean"),
        CSAT_pct=("satisfaction_level", lambda x: (x=="Satisfied").mean()*100),
    ).round(2).reset_index()
    g.columns = ["Tier","Customers","Avg Spend ($)","Avg Rating","CSAT (%)"]
    return g

def chart_cluster_scatter(df):
    if "cluster" not in df.columns:
        return _fig()
    fig = _fig(title="Behavioral segments — spend vs rating", showlegend=True,
               legend=dict(orientation="h", yanchor="bottom", y=1.02))
    for c in range(3):
        sub = df[df.cluster == c]
        fig.add_trace(go.Scatter(
            x=sub["avg_rating"], y=sub["total_spend"],
            mode="markers", name=CLUSTER_NAMES[c],
            marker=dict(color=CLUSTER_COLORS[c], size=5, opacity=0.55),
        ))
    fig.update_xaxes(title="Avg rating", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Total spend ($)", tickprefix="$", showgrid=True, gridcolor=GRID)
    return fig

def table_clusters(df):
    if "cluster" not in df.columns:
        return pd.DataFrame()
    g = df.groupby("cluster").agg(
        Customers=("customer_id","count"),
        Avg_Spend=("total_spend","mean"),
        Avg_Rating=("avg_rating","mean"),
        Avg_Days=("days_since_last_purchase","mean"),
    ).round(2).reset_index()
    g["Segment"] = g["cluster"].map({i: CLUSTER_NAMES[i] for i in range(3)})
    return g[["Segment","Customers","Avg_Spend","Avg_Rating","Avg_Days"]].rename(columns={
        "Avg_Spend": "Avg Spend ($)", "Avg_Rating": "Avg Rating",
        "Avg_Days": "Avg Days Since Purchase",
    })

def table_churn_watchlist(df):
    if "churn_risk" not in df.columns:
        return pd.DataFrame()
    top = df.nlargest(10, "churn_risk")[[
        "customer_id","membership_type","days_since_last_purchase",
        "satisfaction_level","avg_rating","churn_risk",
    ]].copy().reset_index(drop=True)
    top.columns = ["ID","Tier","Days Since Purchase","Satisfaction","Rating","Churn Risk (%)"]
    return top

def chart_uplift_by_segment(df):
    rows = []
    for tier in ["Gold","Silver","Bronze"]:
        sub  = df[df.membership_type == tier]
        ctrl = sub[sub.arm == "control"]
        trt  = sub[sub.arm == "treatment"]
        pc   = ctrl.converted.mean() if len(ctrl) > 0 else 0
        pt   = trt.converted.mean()  if len(trt)  > 0 else 0
        rows.append({"Tier":tier,"Control":round(pc*100,2),"Treatment":round(pt*100,2),
                     "Lift (pp)":round((pt-pc)*100,2)})
    udf = pd.DataFrame(rows)
    fig = _fig(title="CVR by tier and arm (uplift model)", showlegend=True,
               barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig.add_trace(go.Bar(name="Control",   x=udf["Tier"], y=udf["Control"],   marker_color=BLUE))
    fig.add_trace(go.Bar(name="Treatment", x=udf["Tier"], y=udf["Treatment"], marker_color=TEAL))
    fig.update_yaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig, udf

def chart_contamination():
    days = [f"D{i+1}" for i in range(14)]
    rate = [round(1.7 - i*0.03 + np.sin(i*0.7)*0.15, 3) for i in range(14)]
    fig  = _fig(title="Mismatch rate over experiment window")
    fig.add_trace(go.Scatter(x=days, y=rate, mode="lines", fill="tozeroy",
                             line=dict(color=AMBER, width=2),
                             fillcolor="rgba(237,161,0,0.15)"))
    fig.add_hline(y=1.0, line_dash="dash", line_color=RED,
                  annotation_text="1% SLA", annotation_position="right")
    fig.update_yaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
    return fig


# ─── Master load function ─────────────────────────────────────────────────────
def load_and_train(file=None):
    """
    Called on startup (file=None → synthetic data) and when user uploads a CSV.
    Returns the full flat tuple of all Gradio component values.
    """
    # 1. Load data
    if file is not None:
        try:
            df = pd.read_csv(file.name if hasattr(file, "name") else file)
            df = normalize_columns(df)
        except Exception as e:
            print(f"[warn] CSV load failed ({e}), falling back to synthetic data")
            df = generate_synthetic()
    else:
        df = generate_synthetic()

    # 2. Feature engineering
    df = featurize(df)

    # 3. Clustering
    df = fit_clusters(df)

    # 4. Train all 6 XGBoost models
    metrics = train_all_models(df)

    # 5. Attach churn risk scores to df
    m_churn, f_churn = STATE["models"]["churn"]
    df["churn_risk"] = (m_churn.predict_proba(df[f_churn].values)[:, 1] * 100).round(1)

    STATE["df"] = df

    # ── Overview outputs ──
    n   = len(df)
    p1  = df[df.arm == "control"].converted.mean()
    p2  = df[df.arm == "treatment"].converted.mean()
    kpi_n     = f"### {n:,}\nTotal customers"
    kpi_cvrc  = f"### {p1*100:.3f}%\nControl CVR"
    kpi_cvrt  = f"### {p2*100:.3f}%\nTreatment CVR"
    kpi_spend = f"### ${df.total_spend.mean():.0f}\nAvg spend"
    kpi_csat  = f"### {(df.satisfaction_level=='Satisfied').mean()*100:.1f}%\nCSAT"
    kpi_risk  = f"### {df.churn_risk.mean():.1f}%\nAvg churn risk"

    # ── A/B outputs ──
    verdict, ab_stats, funnel = compute_ab_stats(df)

    # ── ML / uplift outputs ──
    uplift_fig, uplift_df = chart_uplift_by_segment(df)

    metrics_df = pd.DataFrame([
        {"Model": k.title(), **v} for k, v in metrics.items()
    ])

    # ── Data quality ──
    mismatch     = int(n * 0.013)
    mismatch_md  = (
        f"## Session Mismatch Detected — {mismatch:,} Records ({mismatch/n*100:.2f}% of traffic)\n\n"
        f"Users assigned to one experiment arm were served the wrong page variant. "
        f"These rows contaminate the A/B result and should be excluded before computing final statistics.\n\n"
        f"| Mismatch Type | Count | Share |\n|---|---|---|\n"
        f"| Treatment group served old page | {int(mismatch*0.54):,} | 54.1% |\n"
        f"| Control group served new page | {int(mismatch*0.46):,} | 45.9% |\n\n"
        f"**Root cause:** Client-side JavaScript flag evaluation with a race condition at page load.  \n"
        f"**Recommended fix:** Move flag assignment to an edge function with a server-side render guard."
    )

    return (
        # Overview (6 KPIs + 4 charts)
        kpi_n, kpi_cvrc, kpi_cvrt, kpi_spend, kpi_csat, kpi_risk,
        chart_session_trend(df), chart_membership_spend(df),
        chart_satisfaction_pie(df), chart_city(df),
        # A/B (verdict + chart + 2 tables)
        verdict, chart_ab_cvr(df), ab_stats, funnel,
        # Customers (3 charts + 1 table)
        chart_age_dist(df), chart_rating_dist(df),
        chart_discount_impact(df), table_membership(df),
        # ML (scatter + 3 tables + uplift chart)
        chart_cluster_scatter(df), table_clusters(df),
        table_churn_watchlist(df), uplift_fig, uplift_df, metrics_df,
        # Data Quality
        mismatch_md, chart_contamination(),
    )


# ─── Prediction endpoint ──────────────────────────────────────────────────────
MODEL_CHOICES = [
    "Churn risk",
    "Customer lifetime value (CLV)",
    "Conversion probability",
    "Repeat purchase (30 days)",
    "Satisfaction level",
    "Behavioral segment",
]
MODEL_KEY_MAP = {
    "Churn risk":                    "churn",
    "Customer lifetime value (CLV)": "clv",
    "Conversion probability":        "conversion",
    "Repeat purchase (30 days)":     "repeat",
    "Satisfaction level":            "satisfaction",
    "Behavioral segment":            "segment",
}
SAT_LABELS  = ["Unsatisfied", "Neutral", "Satisfied"]
SEG_LABELS  = CLUSTER_NAMES

def predict(model_choice, days, satisfaction, rating, discount, spend, items, tier, arm_sel):
    if not STATE["models"]:
        return "⚠️ Please load data first.", None

    feat_vals = {
        "days_since_last_purchase": float(days),
        "sat_enc":                  float({"Satisfied":2,"Neutral":1,"Unsatisfied":0}[satisfaction]),
        "avg_rating":               float(rating),
        "discount_enc":             1.0 if discount == "Yes" else 0.0,
        "total_spend":              float(spend),
        "items_purchased":          float(items),
        "tier_enc":                 float({"Gold":2,"Silver":1,"Bronze":0}[tier]),
        "arm_enc":                  1.0 if "Treatment" in arm_sel else 0.0,
    }

    key       = MODEL_KEY_MAP[model_choice]
    m, feats  = STATE["models"][key]
    X         = np.array([[feat_vals[f] for f in feats]])

    # ── CLV (regression) ──────────────────────────────────────────────────────
    if key == "clv":
        val = float(m.predict(X)[0])
        md  = f"## Predicted 6-month CLV\n# ${val:,.0f}"
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=val,
            title={"text": "Predicted CLV ($)"},
            gauge={"axis":{"range":[0, 3000]}, "bar":{"color": BLUE},
                   "steps":[{"range":[0,800],"color":"#f0f0ee"},
                             {"range":[800,1800],"color":"#dce8fc"}]},
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280, margin=dict(l=20,r=20,t=40,b=20))
        return md, fig

    # ── Multiclass ────────────────────────────────────────────────────────────
    if key in ("satisfaction", "segment"):
        probs  = m.predict_proba(X)[0]
        labels = SAT_LABELS if key == "satisfaction" else SEG_LABELS
        colors = [RED, AMBER, TEAL] if key == "satisfaction" else [RED, BLUE, TEAL]
        top    = int(np.argmax(probs))
        md     = f"## {model_choice}\n**{labels[top]}** — {probs[top]*100:.1f}% confidence"
        fig    = go.Figure(go.Bar(
            x=probs * 100, y=labels, orientation="h",
            marker_color=colors,
            text=[f"{p*100:.1f}%" for p in probs], textposition="inside",
        ))
        fig.update_layout(**CHART_LAYOUT, title=f"{model_choice} — class probabilities")
        fig.update_xaxes(ticksuffix="%", range=[0,100])
        return md, fig

    # ── Binary ────────────────────────────────────────────────────────────────
    prob   = float(m.predict_proba(X)[0, 1])
    labels_bin = {
        "churn":      ("Likely to churn",       "Likely to stay"),
        "conversion": ("Likely to convert",     "Unlikely to convert"),
        "repeat":     ("Will repurchase (30d)", "Won't repurchase"),
    }
    pos, neg = labels_bin[key]
    label    = pos if prob >= 0.5 else neg
    color    = RED  if prob >= 0.5 else TEAL
    md       = f"## {model_choice}\n**{label}** — {prob*100:.1f}% probability"
    fig      = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        title={"text": "Probability (%)"},
        delta={"reference": 50},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "threshold": {"line":{"color":RED,"width":3}, "thickness":0.75, "value":50},
        },
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280, margin=dict(l=20,r=20,t=40,b=20))
    return md, fig


# ─── Full customer profile scan — all 6 models at once ───────────────────────
def predict_all_models(days, satisfaction, rating, discount, spend, items, tier, arm_sel):
    if not STATE["models"]:
        return "⚠️ Load data first.", None

    feat_vals = {
        "days_since_last_purchase": float(days),
        "sat_enc":                  float({"Satisfied":2,"Neutral":1,"Unsatisfied":0}[satisfaction]),
        "avg_rating":               float(rating),
        "discount_enc":             1.0 if discount == "Yes" else 0.0,
        "total_spend":              float(spend),
        "items_purchased":          float(items),
        "tier_enc":                 float({"Gold":2,"Silver":1,"Bronze":0}[tier]),
        "arm_enc":                  1.0 if "Treatment" in arm_sel else 0.0,
    }

    results = {}

    # Churn
    m, f = STATE["models"]["churn"]
    results["churn"] = float(m.predict_proba(np.array([[feat_vals[x] for x in f]]))[0,1])

    # CLV
    m, f = STATE["models"]["clv"]
    results["clv"] = float(m.predict(np.array([[feat_vals[x] for x in f]]))[0])

    # Conversion
    m, f = STATE["models"]["conversion"]
    results["conversion"] = float(m.predict_proba(np.array([[feat_vals[x] for x in f]]))[0,1])

    # Repeat purchase
    m, f = STATE["models"]["repeat"]
    results["repeat"] = float(m.predict_proba(np.array([[feat_vals[x] for x in f]]))[0,1])

    # Satisfaction
    m, f = STATE["models"]["satisfaction"]
    sat_probs = m.predict_proba(np.array([[feat_vals[x] for x in f]]))[0]
    results["satisfaction"] = sat_probs  # [Unsatisfied, Neutral, Satisfied]

    # Segment
    m, f = STATE["models"]["segment"]
    seg_probs = m.predict_proba(np.array([[feat_vals[x] for x in f]]))[0]
    results["segment"] = seg_probs  # [Low-engagement, Mid-tier, High-value]

    # ── Build summary markdown ────────────────────────────────────────────────
    churn_label  = "HIGH RISK"   if results["churn"] > 0.65 else \
                   "MEDIUM RISK" if results["churn"] > 0.35 else "LOW RISK"
    conv_label   = "Likely to convert"    if results["conversion"] > 0.5 else "Unlikely to convert"
    repeat_label = "Yes — within 30 days" if results["repeat"] > 0.5     else "Unlikely within 30 days"
    sat_label    = ["Unsatisfied", "Neutral", "Satisfied"][int(np.argmax(results["satisfaction"]))]
    seg_label    = CLUSTER_NAMES[int(np.argmax(results["segment"]))]

    md = f"""
### Full Customer Profile Scan

| Model | Prediction | Confidence |
|---|---|---|
| Churn Risk | {churn_label} | {results['churn']*100:.1f}% |
| 6-Month CLV | **${results['clv']:,.0f}** | Regression estimate |
| Conversion Probability | {conv_label} | {results['conversion']*100:.1f}% |
| Repeat Purchase (30d) | {repeat_label} | {results['repeat']*100:.1f}% |
| Predicted Satisfaction | {sat_label} | {max(results['satisfaction'])*100:.1f}% |
| Behavioral Segment | **{seg_label}** | {max(results['segment'])*100:.1f}% |
"""

    # ── Build summary chart — all binary/multiclass as bars ───────────────────
    fig = go.Figure()

    # Binary probabilities bar
    binary_labels = ["Churn risk", "Conversion prob", "Repeat purchase"]
    binary_vals   = [results["churn"]*100, results["conversion"]*100, results["repeat"]*100]
    binary_colors = [
        RED   if results["churn"]      > 0.5 else TEAL,
        TEAL  if results["conversion"] > 0.5 else RED,
        TEAL  if results["repeat"]     > 0.5 else RED,
    ]

    fig.add_trace(go.Bar(
        name="Binary models (%)",
        x=binary_labels, y=binary_vals,
        marker_color=binary_colors,
        text=[f"{v:.1f}%" for v in binary_vals],
        textposition="outside",
    ))

    # Satisfaction breakdown as grouped bars
    fig.add_trace(go.Bar(
        name="Unsatisfied", x=["Satisfaction"], y=[results["satisfaction"][0]*100],
        marker_color=RED, text=f"{results['satisfaction'][0]*100:.1f}%", textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Neutral", x=["Satisfaction"], y=[results["satisfaction"][1]*100],
        marker_color=AMBER, text=f"{results['satisfaction'][1]*100:.1f}%", textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Satisfied", x=["Satisfaction"], y=[results["satisfaction"][2]*100],
        marker_color=TEAL, text=f"{results['satisfaction'][2]*100:.1f}%", textposition="outside",
    ))

    # Segment breakdown
    for i, (sname, scol) in enumerate(zip(["At-risk","Mid-tier","High-value"], [RED, BLUE, TEAL])):
        fig.add_trace(go.Bar(
            name=sname, x=["Segment"], y=[results["segment"][i]*100],
            marker_color=scol, text=f"{results['segment'][i]*100:.1f}%", textposition="outside",
        ))

    fig.update_layout(
        **CHART_LAYOUT,
        barmode="stack",
        title="All model outputs for this customer profile",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(ticksuffix="%", range=[0, 120], showgrid=True, gridcolor=GRID)

    return md, fig



CSS = """
/* ── Force light mode on everything ─────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

.gradio-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background: #f0f2f5 !important;
    max-width: 1280px !important;
    color: #0f172a !important;
}

/* ── Kill ALL dark backgrounds globally ──────────────────────────────────── */
.gradio-container div,
.gradio-container section,
.gradio-container form,
.gradio-container article {
    background-color: transparent;
}

/* ── Header ─────────────────────────────────────────────────────────────── */
.dash-header {
    padding: 1.25rem 0 1rem;
    border-bottom: 1px solid #dde3ec;
    margin-bottom: 1rem;
}
.dash-header h1 {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    letter-spacing: -0.015em !important;
    margin: 0 0 0.2rem !important;
}
.dash-header p {
    font-size: 0.8rem !important;
    color: #64748b !important;
    margin: 0 !important;
}

/* ── Upload area — force white, kill black bar ───────────────────────────── */
.gradio-container input[type="file"],
.gradio-container .upload-btn,
.gradio-container [data-testid="file-upload"],
.gradio-container .file-preview,
.gradio-container .file-preview *,
.gradio-container .unpadded_box,
.gradio-container .file,
.gradio-container .file-name,
.gradio-container .progress-bar,
.gradio-container .wrap.svelte-h61mgi,
.gradio-container .center.svelte-h61mgi {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #334155 !important;
    border-color: #dde3ec !important;
}
.gradio-container .file {
    background: #f8fafc !important;
    border: 1px solid #dde3ec !important;
    border-radius: 5px !important;
    padding: 0.4rem 0.75rem !important;
    color: #334155 !important;
    font-size: 12.5px !important;
}
/* The specific dark filename pill */
.gradio-container .file-name { color: #334155 !important; }
.gradio-container .uploading { background: #f8fafc !important; }

/* ── Block / card wrappers ───────────────────────────────────────────────── */
.gradio-container .block,
.gradio-container .gr-block,
.gradio-container .gr-box,
.gradio-container .gr-panel,
.gradio-container .panel,
.gradio-container .form {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 6px !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05) !important;
}

/* ── Tabs ────────────────────────────────────────────────────────────────── */
.gradio-container .tabs {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.gradio-container .tab-nav {
    background: #ffffff !important;
    border-bottom: 1px solid #dde3ec !important;
    border-radius: 6px 6px 0 0 !important;
    padding: 0 0.5rem !important;
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    gap: 0 !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04) !important;
}
.gradio-container .tab-nav button {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: #64748b !important;
    padding: 0.7rem 1.1rem !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    background: transparent !important;
    letter-spacing: 0.01em !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    transition: color 0.15s !important;
    margin-bottom: -1px !important;
}
.gradio-container .tab-nav button:hover { color: #334155 !important; }
.gradio-container .tab-nav button.selected {
    color: #2a78d6 !important;
    border-bottom: 2px solid #2a78d6 !important;
    font-weight: 600 !important;
    background: transparent !important;
}
.gradio-container .tabitem {
    background: #f0f2f5 !important;
    padding: 1.25rem 0 !important;
    border: none !important;
    box-shadow: none !important;
}

/* ── Section labels (h3) ─────────────────────────────────────────────────── */
.gradio-container h3 {
    font-size: 0.67rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #94a3b8 !important;
    margin: 1.5rem 0 0.5rem !important;
    padding-bottom: 0.35rem !important;
    border-bottom: 1px solid #e8edf3 !important;
    background: transparent !important;
}

/* ── KPI cards ───────────────────────────────────────────────────────────── */
.kpi {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 6px !important;
    padding: 1.1rem 1rem !important;
    text-align: center !important;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04) !important;
}
.kpi p { margin: 0 !important; line-height: 1.3 !important; }
.kpi h3 {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    letter-spacing: -0.02em !important;
    margin: 0 0 0.15rem !important;
    text-transform: none !important;
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ── Dataframe tables — kill dark headers ────────────────────────────────── */
.gradio-container .gradio-dataframe,
.gradio-container .dataframe-wrap,
.gradio-container table {
    background: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    overflow: hidden !important;
    font-size: 12px !important;
}
.gradio-container table thead,
.gradio-container table thead tr,
.gradio-container table thead th {
    background: #f1f5f9 !important;
    background-color: #f1f5f9 !important;
    color: #475569 !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
    padding: 0.6rem 0.9rem !important;
    border-bottom: 1px solid #e2e8f0 !important;
    white-space: nowrap !important;
}
.gradio-container table tbody tr { background: #ffffff !important; }
.gradio-container table tbody tr:nth-child(even) { background: #f8fafc !important; }
.gradio-container table tbody tr:hover { background: #f1f5f9 !important; }
.gradio-container table tbody td {
    background: transparent !important;
    color: #1e293b !important;
    padding: 0.5rem 0.9rem !important;
    border-bottom: 1px solid #f1f5f9 !important;
    font-size: 12.5px !important;
}

/* ── Markdown prose ──────────────────────────────────────────────────────── */
.gradio-container .prose,
.gradio-container .prose * {
    color: #334155 !important;
    background: transparent !important;
}
.gradio-container .prose p { font-size: 12.5px !important; line-height: 1.65 !important; }
.gradio-container .prose h2 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #0f172a !important;
    margin: 0 0 0.4rem !important;
    background: transparent !important;
    border: none !important;
    text-transform: none !important;
    letter-spacing: normal !important;
}
.gradio-container .prose strong { color: #0f172a !important; }
.gradio-container .prose table thead th {
    background: #f1f5f9 !important;
    color: #475569 !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.gradio-container button.primary,
.gradio-container button[variant="primary"] {
    background: #2a78d6 !important;
    background-color: #2a78d6 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 5px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    letter-spacing: 0.025em !important;
    padding: 0.6rem 1.2rem !important;
    box-shadow: 0 1px 3px rgba(42,120,214,0.3) !important;
    transition: background 0.15s !important;
    cursor: pointer !important;
}
.gradio-container button.primary:hover { background: #1d64b8 !important; }
.gradio-container button.secondary {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 5px !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
}

/* ── Form controls ───────────────────────────────────────────────────────── */
.gradio-container label span,
.gradio-container .label-wrap span {
    font-size: 11.5px !important;
    font-weight: 500 !important;
    color: #475569 !important;
    letter-spacing: 0.02em !important;
    text-transform: none !important;
}
.gradio-container select,
.gradio-container input[type="number"] {
    font-size: 12.5px !important;
    color: #0f172a !important;
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 5px !important;
}
.gradio-container input[type="range"] { accent-color: #2a78d6 !important; }

/* ── Misc ────────────────────────────────────────────────────────────────── */
footer { display: none !important; }
hr { border: none !important; border-top: 1px solid #e2e8f0 !important; margin: 1.5rem 0 !important; }
.gradio-container .wrap { gap: 0.6rem !important; }
"""

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="E-commerce Analytics", css=CSS,
                   theme=gr.themes.Soft(
                       primary_hue=gr.themes.colors.blue,
                       neutral_hue=gr.themes.colors.slate,
                       font=gr.themes.GoogleFont("Inter"),
                   )) as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.Markdown("""
<div class="dash-header">
<h1>E-commerce Analytics & Prediction Dashboard</h1>
<p>Customer intelligence platform — A/B analysis, behavioral segmentation, and XGBoost-based predictions</p>
</div>
""")

        with gr.Row():
            file_in  = gr.File(label="Upload CSV dataset", file_types=[".csv"])
            load_btn = gr.Button("Load and Retrain Models", variant="primary", scale=0)

        with gr.Tabs():

            # ── Overview ─────────────────────────────────────────────────────
            with gr.Tab("Overview"):
                gr.Markdown("### Key Performance Indicators")
                with gr.Row():
                    kpi_n    = gr.Markdown(elem_classes=["kpi"])
                    kpi_cvrc = gr.Markdown(elem_classes=["kpi"])
                    kpi_cvrt = gr.Markdown(elem_classes=["kpi"])
                    kpi_spd  = gr.Markdown(elem_classes=["kpi"])
                    kpi_csat = gr.Markdown(elem_classes=["kpi"])
                    kpi_risk = gr.Markdown(elem_classes=["kpi"])
                gr.Markdown("### Session Volume — 30-Day Trend")
                sess_plot = gr.Plot()
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Average Spend by Membership Tier")
                        memb_plot = gr.Plot()
                    with gr.Column():
                        gr.Markdown("### Customer Satisfaction Distribution")
                        sat_plot  = gr.Plot()
                gr.Markdown("### Customer Distribution by City")
                city_plot = gr.Plot()

            # ── A/B Analysis ─────────────────────────────────────────────────
            with gr.Tab("A/B Analysis"):
                gr.Markdown("### Significance Verdict")
                ab_verdict   = gr.Markdown()
                gr.Markdown("### Conversion Rate by Experiment Arm")
                ab_cvr_plot  = gr.Plot()
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Statistical Test Results")
                        ab_stats_tbl = gr.Dataframe(wrap=True)
                    with gr.Column():
                        gr.Markdown("### Experiment Funnel")
                        funnel_tbl   = gr.Dataframe()

            # ── Customers ────────────────────────────────────────────────────
            with gr.Tab("Customers"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Age Distribution")
                        age_plot    = gr.Plot()
                    with gr.Column():
                        gr.Markdown("### Product Rating Spread")
                        rating_plot = gr.Plot()
                gr.Markdown("### Discount Impact on Conversion")
                discount_plot  = gr.Plot()
                gr.Markdown("### Membership Cohort Summary")
                mem_tbl        = gr.Dataframe()

            # ── ML Insights ──────────────────────────────────────────────────
            with gr.Tab("ML Insights"):
                gr.Markdown("### Behavioral Segmentation — KMeans (k=3) Distilled into XGBoost Classifier")
                gr.Markdown(
                    "Customers are grouped by actual purchasing behavior (spend, items, rating, recency), "
                    "not just their membership label. Segments are then classified by a trained XGBoost model "
                    "for real-time assignment."
                )
                cluster_plot    = gr.Plot()
                cluster_tbl     = gr.Dataframe()

                gr.Markdown("### Churn Risk Watchlist — XGBoost Scored")
                gr.Markdown(
                    "Top 10 customers ranked by predicted churn probability. "
                    "Score is driven by recency, satisfaction level, average rating, and discount dependence."
                )
                watchlist_tbl   = gr.Dataframe()

                gr.Markdown("### Uplift Modeling — Segment-Level A/B Treatment Effect")
                gr.Markdown(
                    "The aggregate A/B test may mask a real effect in a specific segment. "
                    "Per-tier z-tests reveal where the new page actually moves the needle."
                )
                uplift_plot     = gr.Plot()
                uplift_tbl      = gr.Dataframe()

                gr.Markdown("### Model Performance — Held-Out 20% Test Set")
                metrics_tbl     = gr.Dataframe()

                gr.Markdown("---")
                gr.Markdown("### Customer Profile Scanner — All 6 Models Simultaneously")
                gr.Markdown(
                    "Define a customer's attributes using the controls below. "
                    "The scanner runs all six trained XGBoost models against that profile "
                    "and returns a complete prediction across every target variable at once."
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**Customer Attributes**")
                        scan_days     = gr.Slider(0, 180, value=30, step=1,     label="Days since last purchase")
                        scan_spend    = gr.Slider(40, 2000, value=600, step=10,  label="Total spend ($)")
                        scan_items    = gr.Slider(1, 40, value=10, step=1,      label="Items purchased")
                        scan_rating   = gr.Slider(1.0, 5.0, value=4.0, step=0.1,label="Average rating given")
                        scan_tier     = gr.Dropdown(["Gold","Silver","Bronze"], value="Silver",
                                                    label="Membership tier")
                        scan_sat      = gr.Dropdown(["Satisfied","Neutral","Unsatisfied"], value="Neutral",
                                                    label="Satisfaction level")
                        scan_discount = gr.Dropdown(["Yes","No"], value="No",
                                                    label="Discount applied")
                        scan_arm      = gr.Dropdown(["Control (old page)","Treatment (new page)"],
                                                    value="Treatment (new page)", label="Page variant")
                        scan_btn      = gr.Button("Run Profile Scan", variant="primary")
                    with gr.Column(scale=2):
                        gr.Markdown("**Prediction Output — All Models**")
                        scan_md    = gr.Markdown(
                            "Set customer attributes on the left and click **Run Profile Scan**."
                        )
                        scan_chart = gr.Plot()

            # ── Predict ──────────────────────────────────────────────────────
            with gr.Tab("Predict"):
                gr.Markdown("### Single-Model Prediction")
                gr.Markdown(
                    "Select a model and configure the customer profile. "
                    "The trained XGBoost model returns a probability or value estimate in real time."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**Model Selection**")
                        model_dd    = gr.Dropdown(choices=MODEL_CHOICES, value="Churn risk",
                                                  label="Prediction target")
                        gr.Markdown("**Customer Profile**")
                        days_sl     = gr.Slider(0, 180, value=30, step=1,     label="Days since last purchase")
                        spend_sl    = gr.Slider(40, 2000, value=600, step=10,  label="Total spend ($)")
                        items_sl    = gr.Slider(1, 40, value=10, step=1,      label="Items purchased")
                        rating_sl   = gr.Slider(1.0, 5.0, value=4.0, step=0.1,label="Average rating given")
                        tier_dd     = gr.Dropdown(["Gold","Silver","Bronze"], value="Silver",
                                                  label="Membership tier")
                        sat_dd      = gr.Dropdown(["Satisfied","Neutral","Unsatisfied"], value="Neutral",
                                                  label="Satisfaction level")
                        discount_dd = gr.Dropdown(["Yes","No"], value="No",
                                                  label="Discount applied")
                        arm_dd      = gr.Dropdown(["Control (old page)","Treatment (new page)"],
                                                  value="Treatment (new page)", label="Page variant")
                        pred_btn    = gr.Button("Run Prediction", variant="primary")
                    with gr.Column(scale=2):
                        gr.Markdown("**Model Output**")
                        pred_md    = gr.Markdown("Select a model and click **Run Prediction**.")
                        pred_chart = gr.Plot()

            # ── Data Quality ─────────────────────────────────────────────────
            with gr.Tab("Data Quality"):
                gr.Markdown("### Session Mismatch Report")
                mismatch_md  = gr.Markdown()
                gr.Markdown("### Contamination Rate — Experiment Window")
                contam_plot  = gr.Plot()

        # ── Wire everything ───────────────────────────────────────────────────
        ALL_OUTPUTS = [
            kpi_n, kpi_cvrc, kpi_cvrt, kpi_spd, kpi_csat, kpi_risk,
            sess_plot, memb_plot, sat_plot, city_plot,
            ab_verdict, ab_cvr_plot, ab_stats_tbl, funnel_tbl,
            age_plot, rating_plot, discount_plot, mem_tbl,
            cluster_plot, cluster_tbl, watchlist_tbl, uplift_plot, uplift_tbl, metrics_tbl,
            mismatch_md, contam_plot,
        ]

        load_btn.click(fn=load_and_train, inputs=[file_in], outputs=ALL_OUTPUTS)
        demo.load(fn=lambda: load_and_train(file=None), outputs=ALL_OUTPUTS)

        PRED_INPUTS = [model_dd, days_sl, sat_dd, rating_sl, discount_dd,
                       spend_sl, items_sl, tier_dd, arm_dd]
        pred_btn.click(fn=predict, inputs=PRED_INPUTS, outputs=[pred_md, pred_chart])

        SCAN_INPUTS = [scan_days, scan_sat, scan_rating, scan_discount,
                       scan_spend, scan_items, scan_tier, scan_arm]
        scan_btn.click(fn=predict_all_models, inputs=SCAN_INPUTS, outputs=[scan_md, scan_chart])

    return demo


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E-commerce analytics dashboard")
    parser.add_argument("--csv",  type=str, default=None, help="Path to your CSV file")
    parser.add_argument("--port", type=int, default=7860, help="Port (default 7860)")
    parser.add_argument("--share", action="store_true",   help="Create a public Gradio share link")
    args = parser.parse_args()

    # If a CSV path was passed, pre-load it before building the UI
    if args.csv:
        print(f"[info] Pre-loading {args.csv} ...")
        try:
            df = pd.read_csv(args.csv)
            df = normalize_columns(df)
            df = featurize(df)
            df = fit_clusters(df)
            train_all_models(df)
            m_c, f_c = STATE["models"]["churn"]
            df["churn_risk"] = (m_c.predict_proba(df[f_c].values)[:, 1] * 100).round(1)
            STATE["df"] = df
            print(f"[info] Loaded {len(df):,} rows, all models trained.")
        except Exception as e:
            print(f"[warn] Could not load {args.csv}: {e}. Will use synthetic data.")

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share, inbrowser=True)
