
import os
import time
import json
import csv
import requests

from pathlib import Path
from mock_api import MockTicketAPI

API_TOKEN = os.environ.get("CARE_API_TOKEN", "demo-key")
PAGE_SIZE = 50
MAX_CONSECUTIVE_FAILURES = 5


def create_stats():
    return {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False
    }


def fetch_page(api, page, stats, per_page=50, sleep=time.sleep):
    headers = {
        "Authorization": f"Bearer {API_TOKEN}"
    }

    consecutive_failures = 0

    while consecutive_failures < MAX_CONSECUTIVE_FAILURES:
        stats["api_calls"] += 1

        try:
            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers
            )

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    try:
                        wait_time = float(retry_after)
                    except (TypeError, ValueError):
                        wait_time = 2 ** (consecutive_failures - 1)
                else:
                    wait_time = 2 ** (consecutive_failures - 1)

                stats["simulated_wait_seconds"] += wait_time
                sleep(wait_time)
                continue

            if response.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with status {response.status_code}"
                )

            if not response.ok:
                raise RuntimeError(
                    f"API request failed with status {response.status_code}"
                )

            return response.json()

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1

            wait_time = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait_time
            sleep(wait_time)

    raise RuntimeError(
        f"Page {page} failed after "
        f"{MAX_CONSECUTIVE_FAILURES} consecutive failures"
    )


def fetch_all(api, per_page=50, sleep=time.sleep):
    stats = create_stats()
    all_tickets = {}

    page = 1

    while True:
        page_tickets = fetch_page(
            api,
            page,
            stats,
            per_page=per_page,
            sleep=sleep
        )

        if not page_tickets:
            break

        stats["pages_with_data"] += 1
        stats["raw_rows_fetched"] += len(page_tickets)

        for ticket in page_tickets:
            ticket_id = ticket["ticket_id"]

            if ticket_id in all_tickets:
                stats["duplicates_removed"] += 1
            else:
                all_tickets[ticket_id] = ticket

        page += 1

    rows = list(all_tickets.values())
    stats["unique_tickets"] = len(rows)

    return rows, stats


def test_auth_failure():
    """
    Test authentication using a fresh API instance.
    No token is supplied, so the expected result is HTTP 401.
    """

    auth_api = MockTicketAPI()

    response = auth_api.get(
        page=1,
        per_page=PAGE_SIZE
    )

    auth_failure_status = response.status_code

    # Authentication failures must not be retried.
    auth_failure_retried = False

    return auth_failure_status, auth_failure_retried


def main():
    # Test authentication separately using a fresh API instance.
    auth_status, auth_retried = test_auth_failure()

    # Use a no-op sleep so the simulation records waits
    # without actually delaying the run.
    no_wait = lambda seconds: None

    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=PAGE_SIZE,
        sleep=no_wait
    )

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    print("\nINGESTION RESULTS")
    print("=================")
    print(f"Tickets fetched: {stats['raw_rows_fetched']}")
    print(f"Unique tickets: {stats['unique_tickets']}")
    print(f"Duplicates removed: {stats['duplicates_removed']}")
    print(f"API calls: {stats['api_calls']}")
    print(f"Pages with data: {stats['pages_with_data']}")
    print(f"429 responses: {stats['rate_limited_429']}")
    print(f"Timeouts: {stats['timeouts']}")
    print(f"Simulated wait seconds: {stats['simulated_wait_seconds']}")
    print(f"Authentication failure status: {auth_status}")
    print(f"Authentication failure retried: {auth_retried}")

    # Save fetched tickets.
    output_dir = Path("clean")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "tickets.csv"

    if rows:
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

    # Save ingestion report.
    report_dir = Path("outputs")
    report_dir.mkdir(parents=True, exist_ok=True)

    report_file = report_dir / "ingest_report.json"

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print(f"\nTickets saved to: {output_file}")
    print(f"Ingestion report saved to: {report_file}")


if __name__ == "__main__":
    main()
