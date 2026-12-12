import hashlib
import json
import random
import time
from pathlib import Path

import pandas as pd
from schema_check import validate_record


# ============================================================
# PART A - INTEGRATED DATA CLEANING AND REPORTING
# ============================================================

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

RAW_SUBSCRIBERS = DATA_DIR / "raw_subscribers.csv"
PLANS_FILE = DATA_DIR / "plans.csv"
RAW_USAGE = DATA_DIR / "monthly_usage.csv"
INGESTED_TICKETS = Path("clean/tickets.csv")

CLEAN_SUBSCRIBERS = CLEAN_DIR / "subscribers.csv"
CLEAN_TICKETS = CLEAN_DIR / "tickets.csv"
CLEAN_USAGE = CLEAN_DIR / "monthly_usage.csv"

AUDIT_REPORT = OUTPUT_DIR / "audit_report.csv"
VALIDATION_REPORT = OUTPUT_DIR / "validation_report.csv"
REJECTED_ROWS = OUTPUT_DIR / "rejected_rows.csv"
CLEAN_LOG = OUTPUT_DIR / "clean_log.json"
IMPUTATION_EXPERIMENT = OUTPUT_DIR / "imputation_experiment.csv"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def normalise_whitespace(df):
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return out


def standardise_missing_values(df, preserve_empty=()):
    out = df.copy()
    for col in out.columns:
        placeholders = ["NA", "null", "None"]
        if col not in preserve_empty:
            placeholders = [""] + placeholders
        out[col] = out[col].replace(placeholders, pd.NA)
    return out


# ============================================================
# SCHEMA VALIDATION
# ============================================================

SUBSCRIBER_SCHEMA = {
    "subscriber_id": {"type": str, "required": True},
    "plan_id": {"type": str, "required": True, "allowed": [f"P{i:02d}" for i in range(1, 9)]},
    "contract": {"type": str, "required": True,
                 "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": int, "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": float, "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": int, "required": True, "min": 0, "max": 20},
    "autopay": {"type": str, "required": True, "allowed": ["Yes", "No"]},
}


def validation_rows(raw_df, clean_df):
    rows = []
    for stage, frame in (("raw", raw_df), ("clean", clean_df)):
        field_rule_counts = {}
        rows_with_any = 0

        for record in frame.to_dict(orient="records"):
            found = validate_record(record, SUBSCRIBER_SCHEMA)
            if found:
                rows_with_any += 1
            for field, rule in found:
                field_rule_counts[(field, rule)] = field_rule_counts.get((field, rule), 0) + 1

        for (field, rule), count in sorted(field_rule_counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": count})
        rows.append({
            "stage": stage, "field": "ALL",
            "rule": "rows_with_any_violation", "violations": rows_with_any
        })

    return pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])


# ============================================================
# SUBSCRIBER AUDIT AND CLEANING
# ============================================================

def build_audit_report(raw):
    d = normalise_whitespace(raw)
    d = standardise_missing_values(d, preserve_empty=("cancellation_reason",))

    tenure = pd.to_numeric(d["tenure_months"], errors="coerce")
    charges = pd.to_numeric(d["monthly_charges_inr"], errors="coerce")
    support = pd.to_numeric(d["support_calls_30d"], errors="coerce")
    billed = pd.to_numeric(d["total_billed_inr"], errors="coerce")

    exact_duplicates = int(d.duplicated(keep="first").sum())
    after_exact = d.drop_duplicates(keep="first")
    key_duplicates = int(after_exact.duplicated(["subscriber_id"], keep="first").sum())

    # Count mismatches only where the raw tenure and charges are valid
    # under the assignment's cleaning bounds (before deduplication).
    valid_billing = (
        tenure.between(1, 72)
        & charges.gt(0)
        & billed.notna()
    )
    billing_mismatch = valid_billing & (
        (billed - tenure * charges).abs() > 0.000001
    )

    values = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", int(tenure.isna().sum())),
        ("missing_monthly_charges_inr", int(charges.isna().sum())),
        ("missing_support_calls_30d", int(support.isna().sum())),
        ("missing_plan_id", int(d["plan_id"].isna().sum())),
        ("contract_distinct_raw", int(d["contract"].nunique(dropna=True))),
        ("city_distinct_raw", int(d["city"].nunique(dropna=True))),
        ("tenure_out_of_range", int(((tenure < 1) | (tenure > 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        ("unparseable_signup_date", int(pd.to_datetime(d["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((d["plan_id"].notna() &
                                  ~d["plan_id"].isin([f"P{i:02d}" for i in range(1, 9)])).sum())),
    ]
    return pd.DataFrame(values, columns=["check", "value"])


def clean_subscribers(raw_data, plans_data):
    df = normalise_whitespace(raw_data)
    raw_count = len(df)
    df["_source_row"] = range(len(df))
    df = standardise_missing_values(df, preserve_empty=("cancellation_reason",))

    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()
    # Keep phone numbers as strings, including any leading zero.
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(r"\s*-\s*", "-", regex=True)
        .str.replace(r"\s+", "-", regex=True)
        .str.strip("-")
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["autopay"] = df["autopay"].str.title()

    before = len(df)
    exact_subset = [c for c in df.columns if c != "_source_row"]
    df = df.drop_duplicates(subset=exact_subset, keep="first").copy()
    exact_dropped = before - len(df)

    before = len(df)
    df["_last_updated_sort"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(
        ["subscriber_id", "_last_updated_sort", "_source_row"],
        ascending=[True, False, False], na_position="last"
    )
    df = df.drop_duplicates("subscriber_id", keep="first").copy()
    stale_dropped = before - len(df)
    df = df.drop(columns=["_source_row", "_last_updated_sort"]).reset_index(drop=True)

    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = pd.NA
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA
    df.loc[~df["support_calls_30d"].between(0, 20), "support_calls_30d"] = pd.NA

    valid_plans = set(plans_data["plan_id"].astype(str))
    missing_plan = df["plan_id"].isna()
    unknown_plan = df["plan_id"].notna() & ~df["plan_id"].isin(valid_plans)
    rejected = df.loc[missing_plan | unknown_plan, ["subscriber_id", "plan_id"]].copy()
    rejected["entity"] = "subscriber"
    rejected["record_id"] = rejected["subscriber_id"]
    rejected["reason"] = "unknown_plan_id"
    rejected.loc[missing_plan.loc[rejected.index], "reason"] = "missing_plan_id"
    df = df.loc[df["plan_id"].isin(valid_plans)].copy()

    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    )

    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    eligible = ~(df["tenure_months_imputed"] | df["monthly_charges_inr_imputed"])
    expected_billed = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = (
        eligible & df["total_billed_inr"].notna() &
        ((df["total_billed_inr"] - expected_billed).abs() > 0.000001)
    )

    df["tenure_months"] = df["tenure_months"].round().astype("int64")
    df["support_calls_30d"] = df["support_calls_30d"].round().astype("int64")
    for col in ["retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    columns = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"
    ]
    clean = df.sort_values("subscriber_id").reset_index(drop=True)[columns].copy()

    stats = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
    }
    return clean, rejected[["entity", "record_id", "reason"]], stats


# ============================================================
# TICKET AND MONTHLY USAGE CLEANING
# ============================================================

def clean_tickets(ticket_data, clean_subscriber_data):
    tickets = normalise_whitespace(ticket_data)
    tickets = standardise_missing_values(tickets)
    valid_subscribers = set(clean_subscriber_data["subscriber_id"].astype(str))
    orphan_mask = ~tickets["subscriber_id"].isin(valid_subscribers)

    rejected = tickets.loc[orphan_mask, ["ticket_id"]].copy()
    rejected["entity"] = "ticket"
    rejected["record_id"] = rejected["ticket_id"]
    rejected["reason"] = "orphan_subscriber"

    clean = tickets.loc[~orphan_mask].copy()
    clean["resolution_hours"] = pd.to_numeric(clean["resolution_hours"], errors="coerce")
    clean = clean.sort_values("ticket_id").reset_index(drop=True)
    return clean, rejected[["entity", "record_id", "reason"]], len(rejected)


def clean_monthly_usage(usage_data, clean_subscriber_data):
    usage = normalise_whitespace(usage_data)
    usage = standardise_missing_values(usage)
    usage["data_gb"] = pd.to_numeric(usage["data_gb"], errors="coerce")

    valid_subscribers = set(clean_subscriber_data["subscriber_id"].astype(str))
    orphan_mask = ~usage["subscriber_id"].isin(valid_subscribers)

    rejected = usage.loc[orphan_mask, ["subscriber_id", "month"]].copy()
    rejected["entity"] = "monthly_usage"
    rejected["record_id"] = rejected["subscriber_id"] + "|" + rejected["month"]
    rejected["reason"] = "orphan_subscriber"

    clean = usage.loc[~orphan_mask].copy()
    clean = clean.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    return clean, rejected[["entity", "record_id", "reason"]], len(rejected)


# ============================================================
# PLAN-MEDIAN IMPUTATION EXPERIMENT
# ============================================================

def run_imputation_experiment(clean_subscribers):
    """Evaluate imputers on a seeded holdout of eligible clean subscribers."""
    # Eligible rows have valid raw charges and were not imputed in cleaning.
    d = clean_subscribers.loc[
        ~clean_subscribers["monthly_charges_inr_imputed"]
    ].copy()
    d = d.sort_values("subscriber_id").reset_index(drop=True)

    sample_positions = random.Random(7).sample(range(len(d)), 200)
    holdout = d.iloc[sample_positions].copy()
    training = d.drop(index=sample_positions).copy()

    truth = holdout["monthly_charges_inr"].astype(float).reset_index(drop=True)
    global_mean = training["monthly_charges_inr"].mean()
    global_median = training["monthly_charges_inr"].median()
    plan_medians = training.groupby("plan_id")["monthly_charges_inr"].median()

    predictions = {
        "global_mean": pd.Series([global_mean] * len(holdout), dtype="float64"),
        "global_median": pd.Series([global_median] * len(holdout), dtype="float64"),
        "plan_median": holdout["plan_id"].map(plan_medians).reset_index(drop=True),
    }
    predictions["plan_median"] = predictions["plan_median"].fillna(global_median)

    rows = []
    for strategy, predicted in predictions.items():
        mae = (truth - predicted.reset_index(drop=True)).abs().mean()
        rows.append({"strategy": strategy, "mae_inr": round(float(mae), 2)})

    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


# ============================================================
# REPRODUCIBILITY HASHES AND MAIN PIPELINE
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_pipeline():
    raw_subscribers = read_raw(RAW_SUBSCRIBERS)
    plans = read_raw(PLANS_FILE)
    raw_tickets = read_raw(INGESTED_TICKETS)
    raw_usage = read_raw(RAW_USAGE)

    audit = build_audit_report(raw_subscribers)
    clean_subs, rejected_subs, sub_stats = clean_subscribers(raw_subscribers, plans)
    clean_tix, rejected_tix, rejected_ticket_count = clean_tickets(raw_tickets, clean_subs)
    clean_usage, rejected_usage, rejected_usage_count = clean_monthly_usage(raw_usage, clean_subs)

    validation = validation_rows(raw_subscribers, clean_subs)
    experiment = run_imputation_experiment(clean_subs)

    rejected_all = pd.concat(
        [rejected_subs, rejected_tix, rejected_usage], ignore_index=True
    )[["entity", "record_id", "reason"]]

    clean_subs.to_csv(CLEAN_SUBSCRIBERS, index=False)
    clean_tix.to_csv(CLEAN_TICKETS, index=False)
    clean_usage.to_csv(CLEAN_USAGE, index=False)
    audit.to_csv(AUDIT_REPORT, index=False)
    validation.to_csv(VALIDATION_REPORT, index=False)
    rejected_all.to_csv(REJECTED_ROWS, index=False)
    experiment.to_csv(IMPUTATION_EXPERIMENT, index=False)

    # Hash the three clean datasets after the first complete run.
    paths = [CLEAN_SUBSCRIBERS, CLEAN_TICKETS, CLEAN_USAGE]
    hash_run1 = {p.name: sha256_file(p) for p in paths}

    # Re-run deterministic transformations in memory and rewrite the same outputs.
    clean_subs2, _, _ = clean_subscribers(raw_subscribers, plans)
    clean_tix2, _, _ = clean_tickets(raw_tickets, clean_subs2)
    clean_usage2, _, _ = clean_monthly_usage(raw_usage, clean_subs2)
    clean_subs2.to_csv(CLEAN_SUBSCRIBERS, index=False)
    clean_tix2.to_csv(CLEAN_TICKETS, index=False)
    clean_usage2.to_csv(CLEAN_USAGE, index=False)
    hash_run2 = {p.name: sha256_file(p) for p in paths}

    clean_log = {
        "exact_duplicates_dropped": sub_stats["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": sub_stats["stale_key_duplicates_dropped"],
        "rejected_subscribers": sub_stats["rejected_subscribers"],
        "imputed_tenure_months": sub_stats["imputed_tenure_months"],
        "imputed_monthly_charges_inr": sub_stats["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": sub_stats["imputed_support_calls_30d"],
        "billing_mismatch_flagged": sub_stats["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": sub_stats["signup_date_invalid_flagged"],
        "subscribers_out": len(clean_subs),
        "tickets_out": len(clean_tix),
        "usage_rows_out": len(clean_usage),
        "rejected_tickets": rejected_ticket_count,
        "rejected_usage_rows": rejected_usage_count,
        "sha256_run1": hash_run1,
        "sha256_run2": hash_run2,
    }
    with open(CLEAN_LOG, "w", encoding="utf-8") as file:
        json.dump(clean_log, file, indent=2)

    print("\nPART A CLEANING RESULTS")
    print("=======================")
    print(f"Subscribers: {len(clean_subs)}")
    print(f"Tickets: {len(clean_tix)}")
    print(f"Monthly usage: {len(clean_usage)}")
    print(f"Rejected subscribers: {len(rejected_subs)}")
    print(f"Rejected tickets: {rejected_ticket_count}")
    print(f"Rejected usage rows: {rejected_usage_count}")
    print(f"Combined rejected rows: {len(rejected_all)}")
    print(f"Validation rows: {len(validation)}")
    print(f"Imputation experiment rows: {len(experiment)}")
    print("Reproducible hashes:", hash_run1 == hash_run2)
    print("\nCreated files:")
    for path in [
        CLEAN_SUBSCRIBERS, CLEAN_TICKETS, CLEAN_USAGE, AUDIT_REPORT,
        VALIDATION_REPORT, REJECTED_ROWS, CLEAN_LOG, IMPUTATION_EXPERIMENT
    ]:
        print(f" - {path}")


if __name__ == "__main__":
    run_pipeline()
