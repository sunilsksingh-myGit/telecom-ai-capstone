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

## Part C — Statistical Evidence

### C-1. Hypothesis Testing and Business Interpretation

Five hypothesis tests were performed on the closed-ticket and agent datasets.

| Test | Null hypothesis (H0) | Alternative hypothesis (H1) | Test selection | Result and business interpretation |
|---|---|---|---|---|
| T1 — One-sample t-test | Mean resolution time = 24 hours | Mean resolution time differs from 24 hours | One population mean compared with a fixed benchmark | t = 7.30, p < 0.001. Reject H0. The average resolution time is significantly different from the 24-hour target. |
| T2 — Two-sample t-test | Weekday and weekend mean resolution times are equal | Their mean resolution times differ | Independent weekday and weekend ticket groups | t = -1.34, p approximately 0.18. Fail to reject H0. There is insufficient evidence of a difference in average resolution time between weekdays and weekends. |
| T3 — Paired t-test | Mean agent resolution time before and after is unchanged | Mean agent resolution time before and after differs | Paired measurements for the same 30 agents | t = 4.82, p < 0.001. Reject H0. The agents' average resolution times changed significantly after the intervention. |
| T4 — One-way ANOVA | Mean resolution time is equal across the four metro cities | At least one city has a different mean resolution time | Comparison of more than two independent city groups | F = 12.38, p < 0.001. Reject H0. Resolution performance differs across the four cities; further comparisons would identify which cities differ. |
| T5 — Chi-square test | City and ticket channel are independent | City and ticket channel are associated | Association between two categorical variables using a contingency table | Chi-square = 42.39, p < 0.00001. Reject H0. Ticket-channel usage is associated with the city. |

These results suggest that management should review the 24-hour resolution benchmark, investigate city-level performance differences, and examine how customers use support channels across locations. The weekday/weekend comparison does not provide sufficient evidence of a difference.

### C-2. Type I Error, Statistical Power and Sample-size Trade-off

The simulation used 2,000 studies for each scenario, testing the null hypothesis that mean resolution time equals 24 hours.

| True mean | Sample size | Observed rejection rate | Interpretation |
|---|---:|---:|---|
| 24 hours | 40 | 0.0685 | Type I error rate: 6.85% |
| 28 hours | 40 | 0.2600 | Statistical power: 26.00% |
| 24 hours | 160 | 0.0555 | Type I error rate: 5.55% |
| 28 hours | 160 | 0.8915 | Statistical power: 89.15% |

When the true mean is 24 hours, the measured Type I error rates are close to the intended 5% significance level. When the true mean is 28 hours, increasing the sample size from 40 to 160 raises statistical power from 26% to 89.15%.

The larger sample provides substantially better detection of a four-hour deterioration in resolution time. However, it requires reviewing 120 additional tickets per study, or four times as many tickets. For operational monitoring, a sample of 160 tickets is more effective when detecting smaller performance changes is important, while a sample of 40 requires less review effort but has a greater risk of missing a genuine deterioration.

### C-3. Chart Selection and Communication

Three charts were created to communicate different aspects of service performance and subscriber behaviour.

1. **City bar chart — Mean resolution hours by city:** Compares average closed-ticket resolution time across Bengaluru, Delhi, Hyderabad and Mumbai. A bar chart is suitable because it makes differences between the four city-level averages easy to compare. The vertical axis starts at zero to avoid exaggerating differences.

2. **Resolution-hours histogram — Distribution of closed-ticket resolution times:** Shows how ticket resolution times are distributed across closed tickets. A histogram is appropriate because resolution time is a continuous numerical variable. It helps identify concentration, spread and unusually long resolution times.

3. **Subscriber-feature correlation heatmap — Relationships between numerical features:** Displays correlations among numeric subscriber features. A heatmap makes positive and negative relationships easier to identify and helps explore potential relationships between usage, support activity, charges and churn-related variables.

Together, these charts provide a city-level comparison, a view of ticket-resolution distribution and an overview of relationships among subscriber features.

### C-4. Outlier Detection Trade-off and Manual Review Recommendation

The outlier analysis compared three IQR multiplier rules and a Z-score rule.

| Detection rule | Multiplier / threshold | Flagged tickets |
|---|---:|---:|
| IQR | 1.0 | 254 |
| IQR | 1.5 | 160 |
| IQR | 3.0 | 34 |
| Z-score | 3.0 | 64 |

I would use the **1.5 × IQR rule** as the initial rule for sending unusually slow tickets for manual review. It flags 160 tickets, providing a practical balance between identifying potentially problematic resolution times and keeping the review workload manageable.

The stricter 3.0 × IQR rule flags only 34 tickets. It reduces manual-review effort but may miss moderately slow tickets that still matter to customers.

The looser 1.0 × IQR rule flags 254 tickets. It catches more unusual cases but increases the review workload by 94 tickets compared with the 1.5 × IQR rule.

Outlier flags should be treated as investigation signals rather than proof of poor agent performance. Manual reviewers should consider ticket complexity, priority, category and other operational circumstances before deciding whether corrective action is needed.