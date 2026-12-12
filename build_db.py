import csv
import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("data/care.db")
SCHEMA_PATH = Path("schema.sql")
OUTPUT_DIR = Path("outputs")

FILES = {
    "plans": "data/plans.csv",
    "agents": "data/agents.csv",
    "subscribers": "data/clean/subscribers.csv",
    "tickets": "data/clean/tickets.csv",
    "monthly_usage": "data/clean/monthly_usage.csv",
}


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    ).to_dict(orient="records")


def nullable(value, converter):
    return None if value == "" else converter(value)


def load_data(conn):

    # 1. Load plans
    rows = read_csv(FILES["plans"])

    conn.executemany(
        """
        INSERT INTO plans
        (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["plan_id"],
                r["plan_name"],
                r["line"],
                int(r["monthly_price_inr"]),
                int(r["data_cap_gb"])
            )
            for r in rows
        ]
    )

    # 2. Load agents
    rows = read_csv(FILES["agents"])

    conn.executemany(
        """
        INSERT INTO agents
        (agent_id, agent_name, city, hours_before, hours_after)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                r["agent_id"],
                r["agent_name"],
                r["city"],
                float(r["hours_before"]),
                float(r["hours_after"])
            )
            for r in rows
        ]
    )

    # 3. Load subscribers
    # Exclude bookkeeping and quality flags.
    # Omit country to apply its database default.
    rows = read_csv(FILES["subscribers"])

    conn.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d,
            autopay, signup_date, cancellation_reason,
            retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                int(r["support_calls_30d"]),
                1 if r["autopay"].strip().lower() == "yes" else 0,
                nullable(r["signup_date"], str),
                r["cancellation_reason"],
                int(r["retention_offer_declined"]),
                int(r["churned"])
            )
            for r in rows
        ]
    )

    # 4. Load tickets
    # Empty resolution_hours values become SQL NULL.
    rows = read_csv(FILES["tickets"])

    conn.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category,
            channel, priority, city, agent_id, resolution_hours, text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["ticket_id"],
                r["subscriber_id"],
                r["created_at"],
                r["category"],
                r["channel"],
                r["priority"],
                r["city"],
                r["agent_id"],
                nullable(r["resolution_hours"], float),
                r["text"]
            )
            for r in rows
        ]
    )

    # 5. Load monthly usage
    rows = read_csv(FILES["monthly_usage"])

    conn.executemany(
        """
        INSERT INTO monthly_usage
        (subscriber_id, month, data_gb)
        VALUES (?, ?, ?)
        """,
        [
            (
                r["subscriber_id"],
                r["month"],
                float(r["data_gb"])
            )
            for r in rows
        ]
    )


def get_counts(conn):
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    return {
        table: conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]
        for table in tables
    }


def write_db_counts(counts):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "db_counts.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["table", "rows"])

        for table, count in counts.items():
            writer.writerow([table, count])


def run_constraint_tests(conn):
    results = []

    # Fetch a real subscriber for the duplicate-PK test.
    subscriber = conn.execute(
        """
        SELECT subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d,
               autopay, signup_date, cancellation_reason,
               retention_offer_declined, churned
        FROM subscribers
        WHERE subscriber_id = 'S0001'
        """
    ).fetchone()

    if subscriber is None:
        raise RuntimeError("Subscriber S0001 was not found.")

    agent_id = conn.execute(
        "SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1"
    ).fetchone()[0]

    columns = """
        subscriber_id, name, phone, city, plan_id, contract,
        tenure_months, monthly_charges_inr, support_calls_30d,
        autopay, signup_date, cancellation_reason,
        retention_offer_declined, churned
    """

    # Give the duplicate subscriber ID a unique phone number.
    # This isolates the PRIMARY KEY violation.
    duplicate_values = list(subscriber)

    used_phones = {
        row[0]
        for row in conn.execute("SELECT phone FROM subscribers")
    }

    unique_phone = "8999999999"

    while unique_phone in used_phones:
        unique_phone = str(int(unique_phone) - 1)

    duplicate_values[2] = unique_phone

    # Prepare the five invalid insert tests.
    tests = [
        (
            "fk_unknown_plan",
            f"""
            INSERT INTO subscribers ({columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S_TEST_PLAN", "Test Subscriber", "8111111111",
                "Delhi", "P99", "month-to-month", 12, 299,
                0, 0, None, "", 0, 0
            )
        ),
        (
            "pk_duplicate",
            f"""
            INSERT INTO subscribers ({columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tuple(duplicate_values)
        ),
        (
            "unique_phone",
            f"""
            INSERT INTO subscribers ({columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S_TEST_PHONE", "Test Subscriber", subscriber[2],
                "Delhi", "P01", "month-to-month", 12, 299,
                0, 0, None, "", 0, 0
            )
        ),
        (
            "not_null_name",
            f"""
            INSERT INTO subscribers ({columns})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S_TEST_NAME", None, "8222222222",
                "Delhi", "P01", "month-to-month", 12, 299,
                0, 0, None, "", 0, 0
            )
        ),
        (
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id,
                resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "T_TEST_FK", "S9999", "2026-12-12T10:00:00",
                "billing", "app", "Low", "Delhi", agent_id,
                1.0, "Constraint test"
            )
        )
    ]

    # Execute each invalid test inside its own savepoint.
    for name, sql, values in tests:
        conn.execute("SAVEPOINT constraint_test")

        try:
            conn.execute(sql, values)

            results.append({
                "test": name,
                "raised": False,
                "message": "No exception raised"
            })

        except sqlite3.IntegrityError as exc:
            results.append({
                "test": name,
                "raised": True,
                "message": str(exc)
            })

        finally:
            conn.execute("ROLLBACK TO constraint_test")
            conn.execute("RELEASE constraint_test")

    # Test database defaults for country and support_calls_30d.
    used_phones = {
        row[0]
        for row in conn.execute("SELECT phone FROM subscribers")
    }

    test_phone = "8000000000"

    while test_phone in used_phones:
        test_phone = str(int(test_phone) + 1)

    conn.execute("SAVEPOINT defaults_test")

    try:
        conn.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason,
                retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "S_TEST_DEFAULT", "Default Test", test_phone,
                "Delhi", "P01", "month-to-month", 12, 299,
                0, None, "", 0, 0
            )
        )

        defaults = conn.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'S_TEST_DEFAULT'
            """
        ).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={defaults[0]}; "
                f"support_calls_30d={defaults[1]}"
            )
        })

    finally:
        conn.execute("ROLLBACK TO defaults_test")
        conn.execute("RELEASE defaults_test")

    # Export all six test results.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "constraint_tests.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test", "raised", "message"]
        )
        writer.writeheader()
        writer.writerows(results)

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    required_files = [
        SCHEMA_PATH,
        *[Path(path) for path in FILES.values()]
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Rebuild the database from the clean input files.
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema)

        load_data(conn)
        conn.commit()

        counts_before = get_counts(conn)
        write_db_counts(counts_before)

        results = run_constraint_tests(conn)
        counts_after = get_counts(conn)

        print("\nPART B DATABASE BUILD")
        print("=====================")

        for table, count in counts_after.items():
            print(f"{table}: {count:,}")

        print("\nCONSTRAINT TEST RESULTS")
        print("=======================")

        for result in results:
            print(
                f"{result['test']}: "
                f"raised={result['raised']} | "
                f"{result['message']}"
            )

        print(
            "\nAll five invalid inserts rejected:",
            all(result["raised"] for result in results[:5])
        )

        print(
            "Counts unchanged after tests:",
            counts_before == counts_after
        )

        print("Database:", DB_PATH)
        print(
            "Reports: outputs/db_counts.csv, "
            "outputs/constraint_tests.csv"
        )

    finally:
        conn.close()


if __name__ == "__main__":
    main()
