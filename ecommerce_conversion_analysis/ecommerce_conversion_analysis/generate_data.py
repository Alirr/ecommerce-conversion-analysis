"""Generate realistic synthetic e-commerce session data.

Each row is one website session. Funnel stages are generated sequentially
(product view -> add to cart -> checkout -> purchase) with probabilities that
depend on channel, device, customer type, page speed, and an A/B test
(new checkout design, variant B).
"""
import numpy as np
import pandas as pd

SEED = 42
N_SESSIONS = 60_000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n=N_SESSIONS, seed=SEED):
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    # Weekend + seasonal traffic bump
    w = np.array([1.15 if d.dayofweek >= 5 else 1.0 for d in dates])
    w *= np.where((dates.month == 3) & (dates.day >= 20), 1.35, 1.0)  # spring sale
    date = rng.choice(dates, size=n, p=w / w.sum())

    channel = rng.choice(
        ["Organic Search", "Paid Search", "Social", "Email", "Direct", "Referral"],
        size=n, p=[0.28, 0.20, 0.17, 0.12, 0.15, 0.08])
    device = rng.choice(["Mobile", "Desktop", "Tablet"], size=n, p=[0.58, 0.34, 0.08])
    customer = rng.choice(["New", "Returning"], size=n, p=[0.68, 0.32])
    country = rng.choice(["US", "UK", "Germany", "India", "Canada", "Australia", "Other"],
                         size=n, p=[0.34, 0.12, 0.09, 0.15, 0.08, 0.07, 0.15])
    variant = rng.choice(["A", "B"], size=n)  # checkout design A/B test

    page_load = np.clip(rng.lognormal(0.75, 0.45, n), 0.6, 12)  # seconds
    page_load += np.where(device == "Mobile", 0.8, 0)
    pages = np.clip(rng.poisson(np.where(customer == "Returning", 6.5, 4.0)) + 1, 1, 40)
    duration = np.clip(rng.gamma(2.2, 90, n) * (pages / 5) ** 0.5, 5, 3600)

    ch_eff = pd.Series(channel).map({"Organic Search": 0.15, "Paid Search": 0.0, "Social": -0.35,
                                     "Email": 0.55, "Direct": 0.35, "Referral": 0.05}).values
    dev_eff = pd.Series(device).map({"Mobile": -0.30, "Desktop": 0.25, "Tablet": 0.0}).values
    cust_eff = np.where(customer == "Returning", 0.45, 0.0)
    speed_eff = -0.16 * (page_load - 2.5)
    engage = 0.10 * (pages - 5)

    # Funnel stages
    p_view = sigmoid(1.2 + 0.4 * ch_eff + 0.5 * speed_eff + 0.2 * engage)
    viewed = rng.random(n) < p_view

    p_cart = sigmoid(-2.0 + ch_eff + dev_eff + cust_eff + 0.6 * speed_eff + engage)
    carted = viewed & (rng.random(n) < p_cart)

    p_checkout = sigmoid(0.25 + 0.5 * dev_eff + 0.5 * cust_eff + 0.5 * speed_eff)
    checkout = carted & (rng.random(n) < p_checkout)

    discount = rng.random(n) < np.where(channel == "Email", 0.45, 0.15)
    ab_effect = np.where(variant == "B", 0.28, 0.0)  # true lift of new checkout
    mobile_friction = np.where(device == "Mobile", -0.25, 0.0)
    p_buy = sigmoid(0.30 + ab_effect + mobile_friction + 0.35 * discount + 0.4 * cust_eff + 0.3 * speed_eff)
    purchased = checkout & (rng.random(n) < p_buy)

    base_value = rng.lognormal(4.05, 0.55, n)
    order_value = np.where(purchased,
                           base_value * np.where(discount, 0.88, 1.0) * np.where(customer == "Returning", 1.12, 1.0),
                           0.0).round(2)

    df = pd.DataFrame({
        "session_id": [f"S{i:06d}" for i in range(n)],
        "date": pd.to_datetime(date),
        "channel": channel, "device": device, "customer_type": customer, "country": country,
        "ab_variant": variant,
        "pages_viewed": pages, "session_duration_sec": duration.round(0).astype(int),
        "page_load_sec": page_load.round(2),
        "viewed_product": viewed.astype(int), "added_to_cart": carted.astype(int),
        "started_checkout": checkout.astype(int), "purchased": purchased.astype(int),
        "discount_used": (discount & checkout).astype(int),
        "order_value": order_value,
    }).sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/sessions.csv", index=False)
    print(df.shape, f"overall conversion: {df.purchased.mean():.2%}")
