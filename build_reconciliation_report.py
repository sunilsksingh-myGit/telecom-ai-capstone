import pandas as pd

report = []

def add_result(query, metric, pandas_rows, sqlite_rows,
               max_diff, tolerance, match):
    report.append({
        "query": query,
        "metric": metric,
        "pandas_rows": pandas_rows,
        "sqlite_rows": sqlite_rows,
        "max_absolute_difference": max_diff,
        "tolerance": tolerance,
        "match": bool(match),
    })

def compare_numeric(query, metric, pandas_df, sqlite_df, key,
                    column, tolerance=0.01):
    p = pandas_df.sort_values(key).reset_index(drop=True)
    s = sqlite_df.sort_values(key).reset_index(drop=True)

    keys_match = p[key].equals(s[key])
    nulls_match = p[column].isna().equals(s[column].isna())

    differences = (p[column] - s[column]).abs()
    max_diff = differences.max()

    values_match = (
        differences.fillna(0).le(tolerance + 1e-9).all()
        and nulls_match
    )

    add_result(
        query, metric, len(p), len(s),
        0 if pd.isna(max_diff) else float(max_diff),
        tolerance,
        keys_match and values_match
    )

# Q02 and Q03
for query, pandas_file, sqlite_file in [
    ("Q02", "outputs/pandas_q02_plan_summary.csv",
     "outputs/sql_q02_plan_summary.csv"),
    ("Q03", "outputs/pandas_q03_plan_leftjoin.csv",
     "outputs/sql_q03_plan_leftjoin.csv"),
]:
    p = pd.read_csv(pandas_file)
    s = pd.read_csv(sqlite_file)

    for col in [
        "subscriber_count",
        "avg_monthly_charges_inr",
        "churn_rate_pct",
    ]:
        compare_numeric(query, col, p, s, "plan_id", col)

# Q05
p = pd.read_csv("outputs/pandas_q05_set_operations.csv")
s = pd.read_csv("outputs/sql_q05_set_operations.csv")

for col in p.columns:
    pv = int(p.loc[0, col])
    sv = int(s.loc[0, col])
    add_result("Q05", col, 1, 1, abs(pv - sv), 0, pv == sv)

# Q07
p = pd.read_csv("outputs/pandas_q07_top_per_city.csv")
s = pd.read_csv("outputs/sql_q07_top_per_city.csv")
key = ["city", "subscriber_id"]

identity_match = p[key + ["row_num", "rnk", "dense_rnk"]].equals(
    s[key + ["row_num", "rnk", "dense_rnk"]]
)
add_result("Q07", "subscriber_ids_and_rankings",
           len(p), len(s), 0, 0, identity_match)

for col in ["monthly_charges_inr", "city_avg_charges_inr"]:
    compare_numeric("Q07", col, p, s, key, col)

# Q08
p = pd.read_csv("outputs/pandas_q08_usage_trend.csv")
s = pd.read_csv("outputs/sql_q08_usage_trend.csv")

for col in [
    "usage_oct_gb",
    "usage_sep_gb",
    "usage_change_pct",
    "usage_3m_avg_gb",
]:
    compare_numeric("Q08", col, p, s, "subscriber_id", col)

result = pd.DataFrame(report)
result.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

print(result.to_string(index=False))
print("\nTotal checks:", len(result))
print("Passed:", int(result["match"].sum()))
print("Failed:", int((~result["match"]).sum()))
print("Overall:", "PASS" if result["match"].all() else "CHECK")
print("\nSaved: outputs/sql_pandas_reconciliation.csv")
