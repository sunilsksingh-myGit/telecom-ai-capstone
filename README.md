# Telecom AI Capstone

## Project Overview
Build and evaluate a churn prediction model and a grounded customer care assistant.

## Technology Stack
- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- SQLite
- SQL
- Pytest
- Git and GitHub

## Project Components
1. Data ingestion and cleaning
2. SQL analytics
3. Customer churn prediction
4. AI ticket extraction
5. Grounded customer care assistant

## Part A – Ingest, Validate and Clean

### A-1. Three Important Audit Findings

Three audit findings that could significantly distort a churn prediction model are the 90 missing tenure values, 60 missing monthly charge values, and 90 billing total mismatches. Tenure and monthly charges are important customer attributes, so missing values can reduce the reliability of the model's input features. Billing mismatches can introduce inconsistent financial information and lead to misleading conclusions about customer spending and churn behaviour. These issues were identified in `outputs/audit_report.csv` and addressed through the cleaning and validation process.

### A-2. Imputation Strategy and Trade-off

The imputation experiment compared global mean, global median and plan-level median strategies for `monthly_charges_inr`. Their respective MAEs were ₹194.38, ₹187.15 and ₹50.25. I selected the plan-level median because it produced the lowest MAE, indicating that monthly charges are better estimated using customers on the same plan rather than a single overall value. Choosing a global strategy would produce substantially higher average absolute errors—₹144.13 more for global mean and ₹136.90 more for global median, compared with plan median. However, plan-level median imputation may not be defensible when a plan has too few valid observations to provide a reliable median.

## Part B — SQL Analytics and Database Design

### B-1. Engine Selection and SQL Set Operations

**Benchmark evidence**

The Q07 top-per-city ranking query was benchmarked against the local dataset of 2,388 subscribers. Both SQLite and DuckDB queried native database tables created from the same cleaned subscriber dataset, and their Q07 results were verified to match before timing. After one warm-up execution per engine, the median of 10 measured executions was:

| Engine | Median execution time |
|---|---:|
| SQLite | 4.821 ms |
| DuckDB | 3.576 ms |

DuckDB was approximately 1.35 times faster for this analytical query on the test dataset. Both engines returned 24 rows, with matching subscriber IDs, rankings, monthly charges and city averages.

**Recommendation for a 100-million-row nightly analytical workload**

I would choose DuckDB for the large analytical workload. Its columnar execution model is designed for analytical scans, aggregations, joins and window functions, making it a suitable choice for large batch reporting and feature-generation workloads.

SQLite remains a good choice for lightweight, embedded and transactional use cases because it is simple to deploy and does not require a separate database server. However, I would not select it as the primary engine for this large analytical workload without conducting a representative scale test.

The benchmark above is evidence from only 2,388 rows. It must not be extrapolated as a guaranteed 1.35x speed advantage at 100 million rows. A production decision should also benchmark representative data volume, memory use, concurrency, storage and nightly completion time.

**UNION versus UNION ALL**

The Q05 results demonstrate the difference:

| Operation | Result count |
|---|---:|
| UNION ALL | 1,501 |
| UNION | 1,261 |
| INTERSECT | 240 |
| Billing-only | 642 |

UNION ALL retains duplicate rows, whereas UNION removes duplicate rows from the combined result. In this dataset, UNION ALL returns 240 more rows than UNION, indicating duplicate records across the combined sources.

UNION is appropriate when a distinct combined set is required. UNION ALL is preferable when duplicates are meaningful or should be retained, and it avoids the extra deduplication work.

### B-2. Database Constraints and Real-world Data Quality

The five deliberate invalid inserts were rejected successfully by the database. Each test demonstrates a practical data-integrity safeguard.

| Test | Constraint enforced | Real-world mistake prevented | Possible downstream consequence |
|---|---|---|---|
| fk_unknown_plan | Foreign key on subscribers.plan_id | Assigning a subscriber to a plan that does not exist in the plan master | Incorrect plan reporting, pricing and billing analysis |
| pk_duplicate | Primary key on subscribers.subscriber_id | Creating a second subscriber record with an existing subscriber ID | Duplicate customer records, incorrect counts and inconsistent updates |
| unique_phone | UNIQUE constraint on subscribers.phone | Registering the same phone number against multiple subscriber records | Ambiguous customer identity, account communication and support history |
| not_null_name | NOT NULL constraint on subscribers.name | Saving a subscriber without a required name | Incomplete customer records and problems in customer-facing reports or workflows |
| fk_unknown_subscriber | Foreign key on tickets.subscriber_id | Attaching a support ticket to a subscriber who does not exist | Orphan tickets, inaccurate support metrics and loss of customer-service traceability |

All five invalid inserts raised database errors. The test records were rolled back, and the database row counts remained unchanged. A separate defaults test confirmed that an omitted country is populated as India and an omitted support_calls_30d value is populated as 0.
