
import json
from pathlib import Path

import pandas as pd

from contract import CONTRACT, contract_text, validate_extraction
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "data/clean/tickets.csv"
OUTPUT_DIR = ROOT / "outputs"

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def clean_for_prompt(text):
    """Normalize whitespace without changing the message meaning."""
    return " ".join(str(text).replace("\n", " ").split())


def build_prompt(text, feedback=""):
    """Build the prompt using the shared contract definition."""
    parts = [
        "Instruction: Write only valid JSON following this contract.",
        "CONTRACT:",
        contract_text(),
    ]

    if feedback:
        parts.append(feedback)

    # Keep the customer message as the final prompt line.
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def extract_one(ticket_id, text, max_attempts):
    """Extract and validate; retry with feedback, never repair responses."""
    feedback = ""
    prompt_chars = 0
    last_problems = []

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw_response = mock_extract(prompt, ticket_id, attempt)

        try:
            result = json.loads(raw_response)
        except (json.JSONDecodeError, TypeError):
            last_problems = ["Response was not valid JSON"]
        else:
            last_problems = validate_extraction(result)

            if not last_problems:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                    "prompt_chars": prompt_chars,
                }

        if attempt < max_attempts:
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(last_problems)
                + ". Return a corrected JSON object following the contract."
            )

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": "; ".join(last_problems),
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def run_experiment(tickets, max_attempts):
    results = []
    total_prompt_chars = 0
    total_calls = 0

    for row in tickets.itertuples(index=False):
        text = clean_for_prompt(row.text)

        result = extract_one(
            ticket_id=row.ticket_id,
            text=text,
            max_attempts=max_attempts,
        )

        total_calls += result["attempts"]
        total_prompt_chars += result["prompt_chars"]

        results.append({
            "ticket_id": row.ticket_id,
            "status": result["status"],
            "attempts": result["attempts"],
            "failure_reason": result["failure_reason"],
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
        })

    accepted = sum(r["status"] == "accepted" for r in results)
    rejected = len(results) - accepted

    return results, {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(tickets),
        "prompt_chars": total_prompt_chars,
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    df = df.sort_values("ticket_id").head(300).copy()

    # Apply prompt cleaning and measure the character reduction.
    original_chars = sum(len(str(x)) for x in df["text"])
    cleaned_texts = [clean_for_prompt(x) for x in df["text"]]
    cleaned_chars = sum(len(x) for x in cleaned_texts)

    reduction_pct = (
        (original_chars - cleaned_chars) / original_chars * 100
    )

    cleaning_report = {
        "chars_before": original_chars,
        "chars_after": cleaned_chars,
        "reduction_pct": round(reduction_pct, 2),
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as f:
        json.dump(cleaning_report, f, indent=2)

    # Run the three retry scenarios independently.
    tradeoff_rows = []
    for max_attempts in (1, 2, 3):
        _, metrics = run_experiment(df, max_attempts)
        tradeoff_rows.append(metrics)

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv", index=False
    )

    # Save per-ticket results using exactly two attempts.
    results, _ = run_experiment(df, 2)
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "extraction_results.csv", index=False
    )

    # Compare accepted predictions with the mapped ticket categories.
    comparison = results_df.merge(
        df[["ticket_id", "category"]],
        on="ticket_id",
        how="left",
    )

    accepted_df = comparison[
        comparison["status"] == "accepted"
    ].copy()

    accepted_df["expected_issue_type"] = (
        accepted_df["category"].map(CATEGORY_MAP)
    )

    agreement = (
        accepted_df["issue_type"]
        == accepted_df["expected_issue_type"]
    ).mean()

    quality_report = {
        "accepted": int(len(accepted_df)),
        "issue_type_agreement": round(float(agreement), 4),
    }

    with open(OUTPUT_DIR / "extraction_quality.json", "w") as f:
        json.dump(quality_report, f, indent=2)

    print("PART E1 - EXTRACTION COMPLETE")
    print("Tickets evaluated:", len(df))
    print("\nTRADE-OFF RESULTS")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("\nPROMPT CLEANING")
    print(json.dumps(cleaning_report, indent=2))
    print("\nEXTRACTION QUALITY")
    print(json.dumps(quality_report, indent=2))
    print("\nSaved all four E1 output files.")


if __name__ == "__main__":
    main()
