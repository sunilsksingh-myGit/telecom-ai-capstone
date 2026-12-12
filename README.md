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
