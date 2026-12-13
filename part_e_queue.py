
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


def churn_rate(queue):
    """Churn rate across distinct subscribers in a queue."""
    subscribers = queue.drop_duplicates("subscriber_id")
    return float(subscribers["churned"].mean())


def main():
    # Load source data
    extractions = pd.read_csv(OUTPUT / "extraction_results.csv")
    tickets = pd.read_csv(ROOT / "clean" / "tickets.csv")
    churn_scores = pd.read_csv(OUTPUT / "churn_scores.csv")
    subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")

    # Keep only accepted extractions
    accepted = extractions.loc[
        extractions["status"].eq("accepted")
    ].copy()

    # Attach ticket and subscriber information
    data = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="inner",
        validate="one_to_one",
    )

    data = data.merge(
        churn_scores[
            ["subscriber_id", "risk_band", "churn_probability"]
        ],
        on="subscriber_id",
        how="inner",
        validate="many_to_one",
    )

    data = data.merge(
        subscribers[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="inner",
        validate="many_to_one",
    )

    # Ensure timestamps sort chronologically
    data["created_at"] = pd.to_datetime(data["created_at"])

    urgency_order = {"urgent": 0, "normal": 1, "low": 2}
    risk_order = {"High": 0, "Medium": 1, "Low": 2}

    data["urgency_order"] = data["urgency"].map(urgency_order)
    data["risk_order"] = data["risk_band"].map(risk_order)

    if data[["urgency_order", "risk_order"]].isna().any().any():
        raise ValueError("Unexpected urgency or risk-band value found.")

    # Queue 1: urgency only
    urgency_queue = (
        data.sort_values(
            ["urgency_order", "created_at", "ticket_id"],
            kind="stable",
        )
        .head(25)
        .copy()
    )

    # Queue 2: urgency, then risk band
    risk_queue = (
        data.sort_values(
            ["urgency_order", "risk_order", "created_at", "ticket_id"],
            kind="stable",
        )
        .head(25)
        .copy()
    )

    # Save risk-aware queue
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_queue[output_columns].to_csv(
        OUTPUT / "priority_queue.csv",
        index=False,
    )

    # Evaluate both queues using distinct subscribers
    base_churn_rate = float(subscribers["churned"].mean())

    urgency_distinct = urgency_queue.drop_duplicates("subscriber_id")
    risk_distinct = risk_queue.drop_duplicates("subscriber_id")

    urgency_rate = churn_rate(urgency_queue)
    risk_rate = churn_rate(risk_queue)

    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": int(
            urgency_distinct["subscriber_id"].nunique()
        ),
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": int(
            risk_distinct["subscriber_id"].nunique()
        ),
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": (
            risk_rate / base_churn_rate if base_churn_rate else None
        ),
        "urgency_only_low_band_tickets": int(
            urgency_queue["risk_band"].eq("Low").sum()
        ),
    }

    with (OUTPUT / "queue_evaluation.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(evaluation, file, indent=2)

    print("Accepted extractions:", len(accepted))
    print("Urgency queue tickets:", len(urgency_queue))
    print("Risk-aware queue tickets:", len(risk_queue))
    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=2))
    print("\nFirst risk-aware queue row:")
    print(risk_queue[output_columns].head(1).to_string(index=False))


if __name__ == "__main__":
    main()
