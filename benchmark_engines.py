
import sqlite3
import duckdb
import pandas as pd
import time
import statistics

# Load the same cleaned subscriber data used by the project.
subs = pd.read_csv(
    "data/clean/subscribers.csv",
    dtype={"subscriber_id": str}
)

# Q07 query: identical SQL for both database engines.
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
        ROUND(
            AVG(monthly_charges_inr) OVER (
                PARTITION BY TRIM(city)
            ), 2
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT *
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

# Connect to both engines.
sqlite = sqlite3.connect("data/care.db")
duck = duckdb.connect(":memory:")

# Build a native DuckDB table BEFORE timing.
duck.register("subscriber_source", subs)
duck.execute("""
    CREATE TABLE subscribers AS
    SELECT * FROM subscriber_source
""")
duck.unregister("subscriber_source")

# Check source row counts.
sqlite_count = sqlite.execute(
    "SELECT COUNT(*) FROM subscribers"
).fetchone()[0]

duck_count = duck.execute(
    "SELECT COUNT(*) FROM subscribers"
).fetchone()[0]

print("SQLite subscriber rows:", sqlite_count)
print("DuckDB subscriber rows:", duck_count)

assert sqlite_count == duck_count, "Subscriber row counts differ!"

# Verify that both engines return identical Q07 results.
sqlite_result = sqlite.execute(sql).fetchall()
duck_result = duck.execute(sql).fetchall()

print("SQLite Q07 rows:", len(sqlite_result))
print("DuckDB Q07 rows:", len(duck_result))

assert sqlite_result == duck_result, (
    "Q07 results differ between SQLite and DuckDB!"
)

print("Q07 result comparison: PASSED")

# Measure median execution time after one warm-up.
def measure(connection, query):
    connection.execute(query).fetchall()

    timings = []

    for _ in range(10):
        start = time.perf_counter()
        connection.execute(query).fetchall()
        elapsed = (time.perf_counter() - start) * 1000
        timings.append(elapsed)

    return statistics.median(timings)


sqlite_ms = measure(sqlite, sql)
duck_ms = measure(duck, sql)

print("\nQ07 benchmark - 10 runs, median execution time")
print(f"SQLite: {sqlite_ms:.3f} ms")
print(f"DuckDB: {duck_ms:.3f} ms")
print(f"Dataset rows: {sqlite_count}")
print(f"SQLite / DuckDB ratio: {sqlite_ms / duck_ms:.2f}x")

sqlite.close()
duck.close()
