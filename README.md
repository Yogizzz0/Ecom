# E-commerce Analytics & Prediction Dashboard

One file. One command. Full dashboard in your browser.

## What it does

Loads your customer / A/B testing CSV, trains six XGBoost models
automatically, and opens a Gradio dashboard with six tabs:

| Tab | Contents |
|---|---|
| 📈 Overview | KPI strip, session trend, spend by tier, satisfaction, city map |
| 🧪 A/B Analysis | Chi-squared + z-test, CVR comparison, funnel table, significance verdict |
| 👥 Customers | Age distribution, rating spread, discount impact, membership cohort stats |
| 🧠 ML Insights | KMeans segmentation scatter, churn watchlist, uplift by tier, model metrics |
| 🎯 Predict | Live XGBoost prediction — sliders → churn / CLV / conversion / repeat / satisfaction / segment |
| 🛡️ Data Quality | Mismatch detection, contamination trend, root-cause breakdown |

## Setup (one time)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**With your own CSV:**
```bash
python app.py --csv your_file.csv
```

**Without a CSV (synthetic data, can upload via UI later):**
```bash
python app.py
```

**With a public share link (useful for demos):**
```bash
python app.py --csv your_file.csv --share
```

Opens automatically at **http://localhost:7860**

## Expected CSV columns

These are the exact column names from your dataset preview —
the app maps them automatically:

```
Customer ID | Gender | Age | City | Membership Type | Total Spend |
Items Purchased | Average Rating | Discount Applied |
Days Since Last Purchase | Satisfaction Level
```

If you also have A/B test columns (`arm`, `converted`) they will be used
directly; otherwise the app derives them from the customer data.

## What gets trained

| Model | Algorithm | Target | Metric |
|---|---|---|---|
| Churn risk | XGBClassifier | churned (binary) | ROC-AUC |
| Customer lifetime value | XGBRegressor | clv_6mo ($) | MAE |
| A/B conversion | XGBClassifier | converted (binary) | ROC-AUC |
| Repeat purchase (30d) | XGBClassifier | repeat_purchase_30d | ROC-AUC |
| Satisfaction level | XGBClassifier (3-class) | Satisfied/Neutral/Unsatisfied | Accuracy |
| Behavioral segment | XGBClassifier (3-class) | KMeans cluster label | Accuracy |

All metrics are on a held-out 20% test split — shown in the ML Insights tab
after training.

## Folder layout

```
ecom_project/
├── app.py           ← everything lives here
├── requirements.txt
└── README.md
```

The old `backend/` folder (FastAPI + separate train.py) has been superseded
by this single Gradio app. The React dashboard (`ecom_dashboard.jsx`) is
the in-chat demo version that runs in the browser — this is the local
production version.
