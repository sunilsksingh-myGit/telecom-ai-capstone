
import json


# Single source of truth for both prompt generation and validation.
CONTRACT = {
    "reasoning": {
        "type": "string",
        "rule": "one sentence"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"],
        "note": "Boolean values are not numbers"
    }
}


def contract_text():
    """Serialize the shared contract for the model prompt."""
    return json.dumps(CONTRACT, indent=2)


def validate_extraction(data):
    """Return a list of validation problems. Never repair the response."""
    problems = []

    if not isinstance(data, dict):
        return ["Response must be a JSON object"]

    # Required keys must all be present.
    for key in CONTRACT:
        if key not in data:
            problems.append(f"Missing required key: {key}")

    # Do not accept unexpected keys.
    for key in data:
        if key not in CONTRACT:
            problems.append(f"Unexpected key: {key}")

    for key, rule in CONTRACT.items():
        if key not in data:
            continue

        value = data[key]
        expected = rule["type"]

        if key == "reasoning":
            if not isinstance(value, str) or not value.strip():
                problems.append("reasoning must be a non-empty string")
            elif len(value.strip().split()) == 0:
                problems.append("reasoning must contain one sentence")
            elif value.strip()[-1] not in ".!?":
                problems.append("reasoning must end as a sentence")

        elif key in ("customer_name", "product"):
            if value is not None and not isinstance(value, str):
                problems.append(f"{key} must be a string or null")

        elif key in ("issue_type", "urgency"):
            if not isinstance(value, str):
                problems.append(f"{key} must be a string")
            elif value not in rule["allowed"]:
                problems.append(
                    f"{key} must be one of {rule['allowed']}"
                )

        elif key == "refund_requested":
            if not isinstance(value, bool):
                problems.append("refund_requested must be a boolean")

        elif key == "amount_inr":
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                problems.append("amount_inr must be a number or null")

    return problems
