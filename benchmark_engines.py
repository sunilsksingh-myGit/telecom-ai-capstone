import sqlite3
import duckdb
import pandas as pd
import time
import statistics

subs = pd.read_csv(
    "data/clean/subscribers.csv"
)[["subscriber_id", "city", "monthly_charges_inr"]].copy()

sql = """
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
        ROUND(AVG(monthly_charges_inr) OVER (
            PARTITION BY TRIM(city)
        ), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT *
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

sqlite = sqlite3.connect("data/care.db")
duck = duckdb.connect(":memory:")
duck.register("subscriber_source", subs)

# SQLite uses the existing database table
sqlite_sql = sql.replace("FROM subscribers", "FROM subscribers")

# DuckDB uses the registered Pandas table
duck_sql = sql.replace("FROM subscribers", "FROM subscriber_source")

def measure(connection, query):
    connection.execute(query).fetchall()

    timings = []
    for _ in range(10):
        start = time.perf_counter()
        connection.execute(query).fetchall()
        timings.append((time.perf_counter() - start) * 1000)

    return statistics.median(timings)

sqlite_ms = measure(sqlite, sqlite_sql)
duck_ms = measure(duck, duck_sql)

print("Q07 benchmark — 10 runs, median execution time")
print(f"SQLite: {sqlite_ms:.3f} ms")
print(f"DuckDB: {duck_ms:.3f} ms")
print(f"Dataset rows: {len(subs)}")
print(f"SQLite / DuckDB ratio: {sqlite_ms / duck_ms:.2f}x")

sqlite.close()
duck.close()
