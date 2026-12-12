import duckdb
import pandas as pd

# Load the cleaned subscriber data independently
subs = pd.read_csv("data/clean/subscribers.csv")

# Exclude bookkeeping columns and retain required business fields
subs = subs[
    ["subscriber_id", "city", "monthly_charges_inr"]
].copy()

# Connect to an in-memory DuckDB database
con = duckdb.connect(database=":memory:")

# Register Pandas data as a DuckDB table
con.register("subscriber_source", subs)

# Execute Q07 independently in DuckDB
duckdb_q07 = con.execute("""
    WITH ranked AS (
        SELECT
            TRIM(city) AS city,
            subscriber_id,
            monthly_charges_inr,

            ROW_NUMBER() OVER (
                PARTITION BY TRIM(city)
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,

            RANK() OVER (
                PARTITION BY TRIM(city)
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,

            DENSE_RANK() OVER (
                PARTITION BY TRIM(city)
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,

            ROUND(
                AVG(monthly_charges_inr) OVER (
                    PARTITION BY TRIM(city)
                ), 2
            ) AS city_avg_charges_inr

        FROM subscriber_source
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        city_avg_charges_inr
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city, row_num
""").df()

# Read the independently generated SQLite Q07 result
sqlite_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")

columns = [
    "city",
    "subscriber_id",
    "monthly_charges_inr",
    "row_num",
    "rnk",
    "dense_rnk",
    "city_avg_charges_inr",
]

duckdb_q07 = duckdb_q07[columns].reset_index(drop=True)
sqlite_q07 = sqlite_q07[columns].reset_index(drop=True)

# Compare identifiers and ranking results
identity_match = duckdb_q07[
    ["city", "subscriber_id", "row_num", "rnk", "dense_rnk"]
].equals(
    sqlite_q07[
        ["city", "subscriber_id", "row_num", "rnk", "dense_rnk"]
    ]
)

# Compare decimal values within 0.01, with floating-point epsilon
numeric_columns = [
    "monthly_charges_inr",
    "city_avg_charges_inr",
]

results = []

for col in numeric_columns:
    max_diff = (
        duckdb_q07[col] - sqlite_q07[col]
    ).abs().max()

    results.append({
        "comparison": col,
        "sqlite_rows": len(sqlite_q07),
        "duckdb_rows": len(duckdb_q07),
        "max_absolute_difference": max_diff,
        "tolerance": 0.010000001,
        "match": bool(max_diff <= 0.010000001),
    })

results.append({
    "comparison": "city_subscriber_and_rankings",
    "sqlite_rows": len(sqlite_q07),
    "duckdb_rows": len(duckdb_q07),
    "max_absolute_difference": 0,
    "tolerance": 0,
    "match": bool(identity_match),
})

comparison = pd.DataFrame(results)
comparison.to_csv("outputs/engine_comparison.csv", index=False)

# Save DuckDB output for inspection
duckdb_q07.to_csv("outputs/duckdb_q07_top_per_city.csv", index=False)

print("Q07 — SQLITE VS DUCKDB")
print("SQLite rows:", len(sqlite_q07))
print("DuckDB rows:", len(duckdb_q07))
print("City, subscriber IDs and rankings match:", identity_match)
print(comparison.to_string(index=False))

print(
    "\nENGINE COMPARISON:",
    "PASS" if comparison["match"].all() and identity_match else "CHECK"
)

con.close()
