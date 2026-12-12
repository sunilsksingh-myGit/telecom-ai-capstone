"""Reusable schema validation helpers for the Telecom AI Capstone."""


def validate_record(record, schema):
    """Validate one record against a schema.

    Parameters
    ----------
    record : mapping
        Record values, typically a dictionary from a CSV row.
    schema : mapping
        Field definitions. Supported keys are:
        type, required, min, max, allowed.

    Returns
    -------
    list[tuple[str, str]]
        Validation violations as (field, rule) pairs.
    """
    violations = []
    missing_tokens = ("", "NA", "null", "None")

    for field, rules in schema.items():
        value = record.get(field, "")
        value = "" if value is None else str(value).strip()

        if rules.get("required", False) and value in missing_tokens:
            violations.append((field, "required"))
            continue

        if value in missing_tokens:
            continue

        expected_type = rules.get("type")
        converted = value

        if expected_type is int:
            try:
                converted = int(value)
            except (TypeError, ValueError):
                violations.append((field, "type"))
                continue
        elif expected_type is float:
            try:
                converted = float(value)
            except (TypeError, ValueError):
                violations.append((field, "type"))
                continue
        elif expected_type is str:
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue

        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations
