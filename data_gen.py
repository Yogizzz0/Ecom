"""
Generates a synthetic customer + A/B session table shaped like the columns
you shared (Customer ID, Gender, Age, City, Membership Type, Total Spend,
Items Purchased, Average Rating, Discount Applied, Days Since Last Purchase,
Satisfaction Level) plus an experiment arm and derived outcome labels.

Swap this out for a real loader (`pd.read_csv("ab_data.csv")` merged with
your customer table) once you have the full files — the training code in
train.py doesn't care where the DataFrame comes from, only that these
columns exist.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 5000

CITIES = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix", "Philadelphia", "San Diego"]
TIERS = ["Gold", "Silver", "Bronze"]
TIER_BASE = {"Gold": 950, "Silver": 640, "Bronze": 290}


def generate(n=N, seed=42):
    rng = np.random.default_rng(seed)
    tier = rng.choice(TIERS, size=n, p=[0.25, 0.45, 0.30])
    tier_base = np.array([TIER_BASE[t] for t in tier])

    total_spend = np.clip(tier_base + rng.normal(0, tier_base * 0.3, n), 40, None).round(2)
    items_purchased = np.clip((tier_base / 70 + rng.normal(0, 3, n)).round().astype(int), 1, None)
    avg_rating = np.clip(rng.normal(3.9, 0.6, n), 1, 5).round(1)
    discount_applied = rng.random(n) > 0.5
    days_since_last_purchase = rng.integers(0, 180, n)
    age = rng.integers(18, 70, n)
    gender = rng.choice(["Male", "Female"], size=n)
    city = rng.choice(CITIES, size=n)
    arm = rng.choice(["control", "treatment"], size=n)

    # Satisfaction driven by rating + recency + discount dependence
    sat_score = (
        (avg_rating - 3) * 0.9
        - days_since_last_purchase / 90
        + discount_applied * 0.3
        + rng.normal(0, 0.5, n)
    )
    satisfaction = np.select(
        [sat_score > 0.4, sat_score > -0.4],
        ["Satisfied", "Neutral"],
        default="Unsatisfied",
    )

    # Churn: high recency + low satisfaction + low rating -> higher churn odds
    churn_logit = (
        -2.0
        + (days_since_last_purchase / 90) * 2.3
        + (satisfaction == "Unsatisfied") * 1.6
        + (satisfaction == "Neutral") * 0.7
        + np.clip((4.2 - avg_rating) / 2.2, 0, None) * 1.1
        + discount_applied * 0.15
    )
    churned = rng.random(n) < 1 / (1 + np.exp(-churn_logit))

    # Repeat purchase within 30 days
    repeat_logit = (
        1.2
        - days_since_last_purchase / 45
        + items_purchased * 0.05
        + (satisfaction == "Satisfied") * 0.8
        - (satisfaction == "Unsatisfied") * 0.9
        + discount_applied * 0.25
    )
    repeat_purchase_30d = rng.random(n) < 1 / (1 + np.exp(-repeat_logit))

    # A/B conversion: treatment helps Gold/Silver, hurts/no-effect Bronze
    tier_lift = np.select(
        [tier == "Gold", tier == "Silver"], [0.055, 0.01], default=-0.01
    )
    base_conv = np.select(
        [tier == "Gold", tier == "Silver"], [0.34, 0.30], default=0.27
    )
    conv_prob = base_conv + (arm == "treatment") * tier_lift
    converted = rng.random(n) < conv_prob

    # CLV: next-6-month expected spend
    clv = (
        total_spend * 1.8
        + items_purchased * 15
        + (avg_rating - 3) * 80
        - days_since_last_purchase * 2.2
        + (tier == "Gold") * 150
        + rng.normal(0, 120, n)
    ).clip(min=0).round(2)

    df = pd.DataFrame({
        "customer_id": np.arange(101, 101 + n),
        "gender": gender,
        "age": age,
        "city": city,
        "membership_type": tier,
        "total_spend": total_spend,
        "items_purchased": items_purchased,
        "avg_rating": avg_rating,
        "discount_applied": discount_applied,
        "days_since_last_purchase": days_since_last_purchase,
        "satisfaction_level": satisfaction,
        "arm": arm,
        "converted": converted,
        "churned": churned,
        "repeat_purchase_30d": repeat_purchase_30d,
        "clv_6mo": clv,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("synthetic_customers.csv", index=False)
    print(f"Wrote synthetic_customers.csv with {len(df)} rows")
