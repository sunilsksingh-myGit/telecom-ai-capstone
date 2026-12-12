import pandas as pd

# Read the original cleaned source data
plans = pd.read_csv("data/plans.csv")
subs = pd.read_csv("data/clean/subscribers.csv")

# Keep only business columns; exclude bookkeeping columns
subs = subs[
    [
        "subscriber_id",
        "plan_id",
        "monthly_charges_inr",
        "churned",
    ]
].copy()

# Independent Pandas aggregation
summary = (
    subs.groupby("plan_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        avg_monthly_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean"),
    )
    .reset_index()
)

summary["avg_monthly_charges_inr"] = (
    summary["avg_monthly_charges_inr"].round(2)
)
summary["churn_rate_pct"] = (
    summary["churn_rate_pct"].mul(100).round(2)
)

# Q02: INNER JOIN — plans with subscribers only
pandas_q02 = plans.merge(summary, on="plan_id", how="inner")
pandas_q02 = pandas_q02.sort_values("plan_id").reset_index(drop=True)

# Q03: LEFT JOIN — retain all plans, including zero-subscriber plans
pandas_q03 = plans.merge(summary, on="plan_id", how="left")
pandas_q03["subscriber_count"] = (
    pandas_q03["subscriber_count"].fillna(0).astype(int)
)
pandas_q03 = pandas_q03.sort_values("plan_id").reset_index(drop=True)

# Read independently generated SQLite query results
sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")

# Compare relevant columns, allowing 0.01 tolerance for decimals
compare_cols = [
    "plan_id",
    "subscriber_count",
    "avg_monthly_charges_inr",
    "churn_rate_pct",
]

def compare(label, pandas_result, sql_result):
    left = pandas_result[compare_cols].sort_values("plan_id").reset_index(drop=True)
    right = sql_result[compare_cols].sort_values("plan_id").reset_index(drop=True)

    same_ids = left["plan_id"].equals(right["plan_id"])
    same_counts = left["subscriber_count"].equals(right["subscriber_count"])

    avg_diff = (
        left["avg_monthly_charges_inr"] -
        right["avg_monthly_charges_inr"]
    ).abs()

    churn_diff = (
        left["churn_rate_pct"] -
        right["churn_rate_pct"]
    ).abs()

    avg_ok = avg_diff.fillna(0).le(0.01).all()
    churn_ok = churn_diff.fillna(0).le(0.01).all()

    passed = same_ids and same_counts and avg_ok and churn_ok

    print(f"\n{label}")
    print("Pandas rows:", len(left))
    print("SQLite rows:", len(right))
    print("Plan IDs match:", same_ids)
    print("Subscriber counts match:", same_counts)
    print("Average charges within 0.01:", avg_ok)
    print("Churn rates within 0.01:", churn_ok)
    print("RECONCILIATION:", "PASS" if passed else "CHECK")

    if not passed:
        print("\nPandas result:")
        print(left.to_string(index=False))
        print("\nSQLite result:")
        print(right.to_string(index=False))

compare("Q02 — INNER JOIN", pandas_q02, sql_q02)
compare("Q03 — LEFT JOIN", pandas_q03, sql_q03)

# Save independent Pandas results for inspection
pandas_q02.to_csv("outputs/pandas_q02_plan_summary.csv", index=False)
pandas_q03.to_csv("outputs/pandas_q03_plan_leftjoin.csv", index=False)

# Q05: Independent Pandas set-operation reconciliation
tickets = pd.read_csv("data/clean/tickets.csv")

billing = set(
    tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna()
)
router = set(
    tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna()
)

pandas_q05 = pd.DataFrame([{
    "n_union_all": len(billing) + len(router),
    "n_union": len(billing | router),
    "n_intersect": len(billing & router),
    "n_billing_only": len(billing - router),
}])

sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")

print("\nQ05 — SET OPERATIONS")
for col in pandas_q05.columns:
    p_value = int(pandas_q05.loc[0, col])
    s_value = int(sql_q05.loc[0, col])
    print(f"{col}: Pandas={p_value}, SQLite={s_value}, Match={p_value == s_value}")

pandas_q05.to_csv("outputs/pandas_q05_set_operations.csv", index=False)

# Q07: Independent Pandas ranking reconciliation
q07_source = subs.merge(
    pd.read_csv("data/clean/subscribers.csv")[["subscriber_id", "city"]],
    on="subscriber_id",
    how="left"
)

# Normalize city whitespace, matching the SQL TRIM(city)
q07_source["city"] = q07_source["city"].str.strip()

# Sort deterministically for ROW_NUMBER
q07_source = q07_source.sort_values(
    ["city", "monthly_charges_inr", "subscriber_id"],
    ascending=[True, False, True]
).copy()

# Reproduce all three SQL ranking functions
q07_source["row_num"] = (
    q07_source.groupby("city").cumcount() + 1
)

q07_source["rnk"] = (
    q07_source.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
    .astype(int)
)

q07_source["dense_rnk"] = (
    q07_source.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
    .astype(int)
)

q07_source["city_avg_charges_inr"] = (
    q07_source.groupby("city")["monthly_charges_inr"]
    .transform("mean").round(2)
)

pandas_q07 = (
    q07_source[q07_source["row_num"] <= 3][
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ]
    .sort_values(["city", "row_num"])
    .reset_index(drop=True)
)

sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")

q07_cols = [
    "city",
    "subscriber_id",
    "monthly_charges_inr",
    "row_num",
    "rnk",
    "dense_rnk",
    "city_avg_charges_inr",
]

left = pandas_q07[q07_cols].reset_index(drop=True)
right = sql_q07[q07_cols].reset_index(drop=True)

same_rows = left[["city", "subscriber_id", "row_num", "rnk", "dense_rnk"]].equals(
    right[["city", "subscriber_id", "row_num", "rnk", "dense_rnk"]]
)
same_charges = (
    (left["monthly_charges_inr"] - right["monthly_charges_inr"])
    .abs().le(0.01).all()
)
same_averages = (
    (left["city_avg_charges_inr"] - right["city_avg_charges_inr"])
    .abs().le(0.01).all()
)

print("\nQ07 — RANKING")
print("Pandas rows:", len(left))
print("SQLite rows:", len(right))
print("Subscriber IDs and ranks match:", same_rows)
print("Monthly charges within 0.01:", same_charges)
print("City averages within 0.01:", same_averages)
print(
    "RECONCILIATION:",
    "PASS" if same_rows and same_charges and same_averages else "CHECK"
)

pandas_q07.to_csv("outputs/pandas_q07_top_per_city.csv", index=False)

# Q08: Independent Pandas usage trend reconciliation
usage = pd.read_csv("data/clean/monthly_usage.csv")

usage["month"] = pd.to_datetime(usage["month"], format="%Y-%m")

usage = usage.sort_values(
    ["subscriber_id", "month"]
).copy()

grouped = usage.groupby("subscriber_id")["data_gb"]

# Previous month's usage
usage["usage_sep_gb"] = grouped.shift(1)

# Three-month moving average, including current month
usage["usage_3m_avg_gb"] = grouped.transform(
    lambda x: x.rolling(window=3, min_periods=3).mean()
)

# Select October 2026
october = usage[
    usage["month"] == pd.Timestamp("2026-10-01")
].copy()

pandas_q08 = pd.DataFrame({
    "subscriber_id": october["subscriber_id"],
    "usage_oct_gb": october["data_gb"].round(2),
    "usage_sep_gb": october["usage_sep_gb"].round(2),
    "usage_change_pct": (
        (october["data_gb"] - october["usage_sep_gb"])
        / october["usage_sep_gb"] * 100
    ).round(2),
    "usage_3m_avg_gb": october["usage_3m_avg_gb"].round(2),
}).sort_values("subscriber_id").reset_index(drop=True)

sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
sql_q08 = sql_q08.sort_values("subscriber_id").reset_index(drop=True)

q08_cols = [
    "subscriber_id",
    "usage_oct_gb",
    "usage_sep_gb",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

left = pandas_q08[q08_cols]
right = sql_q08[q08_cols]

same_ids = left["subscriber_id"].equals(right["subscriber_id"])

numeric_cols = q08_cols[1:]
differences = {
    col: (left[col] - right[col]).abs().le(0.010000001).all()
    for col in numeric_cols
}

passed = same_ids and all(differences.values())

print("\nQ08 — USAGE TREND")
print("Pandas rows:", len(left))
print("SQLite rows:", len(right))
print("Subscriber IDs match:", same_ids)

for col, result in differences.items():
    print(f"{col} within 0.01:", result)

print("RECONCILIATION:", "PASS" if passed else "CHECK")

pandas_q08.to_csv("outputs/pandas_q08_usage_trend.csv", index=False)
