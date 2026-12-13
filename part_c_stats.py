
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATA_FILE = Path("data/clean/tickets.csv")
OUTPUT_DIR = Path("outputs")


def load_closed_tickets():
    """Load tickets with a valid, non-empty resolution_hours value."""
    df = pd.read_csv(DATA_FILE)

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"], errors="coerce"
    )

    closed = df.loc[
        df["resolution_hours"].notna()
    ].copy()

    return closed


def descriptive_statistics(closed):
    """Calculate the required descriptive statistics."""
    values = closed["resolution_hours"]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    results = {
        "mean": values.mean(),
        "median": values.median(),
        "std_sample": values.std(ddof=1),
        "std_population": values.std(ddof=0),
        "skew": values.skew(),
        "q1": q1,
        "q3": q3,
    }

    output = pd.DataFrame(
        results.items(),
        columns=["metric", "value"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(
        OUTPUT_DIR / "descriptives.csv",
        index=False
    )

    return results


def detect_outliers(closed, stats):
    """Apply the IQR and population-standard-deviation z-score rules."""
    values = closed["resolution_hours"]

    q1 = stats["q1"]
    q3 = stats["q3"]
    iqr = q3 - q1

    records = []

    # IQR upper-fence rules
    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr

        count = int((values > upper_fence).sum())

        records.append({
            "method": "IQR",
            "parameter": multiplier,
            "count": count,
        })

    # Z-score using population standard deviation
    population_std = stats["std_population"]

    z_scores = (
        values - stats["mean"]
    ) / population_std

    z_count = int((z_scores.abs() > 3).sum())

    records.append({
        "method": "z_score",
        "parameter": 3.0,
        "count": z_count,
    })

    output = pd.DataFrame(
        records,
        columns=["method", "parameter", "count"]
    )

    output.to_csv(
        OUTPUT_DIR / "outliers.csv",
        index=False
    )

    return output



def main():
    closed = load_closed_tickets()

    print("PART C — C1 DESCRIPTIVE STATISTICS")
    print("=" * 45)
    print("Closed tickets:", len(closed))

    if len(closed) != 3492:
        raise ValueError(
            f"Expected 3492 closed tickets, found {len(closed)}"
        )

    stats = descriptive_statistics(closed)

    print("\nDESCRIPTIVE STATISTICS")
    for metric, value in stats.items():
        print(f"{metric}: {value:.4f}")

    outliers = detect_outliers(closed, stats)

    print("\nOUTLIER RESULTS")
    print(outliers.to_string(index=False))

    sampling = sampling_analysis(closed)

    print("\nSAMPLING RESULTS")
    print(sampling.to_string(index=False))

    clt = clt_analysis(closed)

    print("\nCENTRAL LIMIT THEOREM RESULTS")
    for key, value in clt.items():
        print(f"{key}: {value:.4f}")

    print("\nSaved all C1 and C2 outputs.")


    tests = hypothesis_tests(closed)

    print("\nHYPOTHESIS TEST RESULTS")
    print(tests.to_string(index=False))

    print("\nSaved outputs/hypothesis_tests.csv")


    intervals = confidence_intervals(closed)

    print("\n95% CONFIDENCE INTERVALS")
    print(intervals.to_string(index=False))

    error_rates = error_rate_simulations(closed)

    print("\nTYPE I ERROR / POWER SIMULATION RESULTS")
    print(error_rates.to_string(index=False))

    print("\nSaved:")
    print("outputs/confidence_intervals.csv")
    print("outputs/error_rates.csv")



def city_total_variation_distance(sample, population):
    """Calculate half the sum of absolute city-share differences."""
    sample_shares = sample["city"].value_counts(normalize=True)
    population_shares = population["city"].value_counts(normalize=True)

    all_cities = sample_shares.index.union(population_shares.index)

    sample_shares = sample_shares.reindex(
        all_cities, fill_value=0
    )
    population_shares = population_shares.reindex(
        all_cities, fill_value=0
    )

    return 0.5 * (
        sample_shares - population_shares
    ).abs().sum()


def sampling_analysis(closed):
    """Compare convenience, stratified and simple random samples."""
    population_mean = closed["resolution_hours"].mean()

    # Simple random sample
    srs = closed.sample(400, random_state=7)


    # Proportional stratified sampling with largest-remainder allocation
    city_counts = closed["city"].value_counts().sort_index()
    quotas = city_counts * (400 / len(closed))

    allocations = np.floor(quotas).astype(int)
    remaining = 400 - allocations.sum()

    remainders = (quotas - allocations).sort_values(
        ascending=False,
        kind="stable"
    )

    for city in remainders.index[:remaining]:
        allocations.loc[city] += 1

    stratified_parts = []

    for city, group in closed.groupby("city", sort=True):
        stratified_parts.append(
            group.sample(
                n=int(allocations.loc[city]),
                random_state=7
            )
        )

    stratified = pd.concat(stratified_parts)


    # Convenience sample: first 400 after sorting by city and date
    convenience = (
        closed.sort_values(["city", "created_at"])
        .head(400)
    )

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience,
    }

    records = []

    for method, sample in samples.items():
        records.append({
            "method": method,
            "n": len(sample),
            "mean_error": abs(
                sample["resolution_hours"].mean() - population_mean
            ),
            "city_tvd": city_total_variation_distance(
                sample, closed
            ),
        })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / "sampling.csv",
        index=False
    )

    return result


def clt_analysis(closed):
    """Simulate the sampling distribution of the mean."""
    values = closed["resolution_hours"].to_numpy()

    rng = np.random.default_rng(42)

    sample_means = np.array([
        rng.choice(values, size=50, replace=True).mean()
        for _ in range(500)
    ])

    empirical_sd = sample_means.std(ddof=1)
    theoretical_se = values.std(ddof=0) / np.sqrt(50)

    result = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }

    import json

    with open(OUTPUT_DIR / "clt.json", "w") as f:
        json.dump(result, f, indent=4)

    return result


def hypothesis_tests(closed):
    """Run the five hypothesis tests required by Part C."""

    alpha = 0.05
    results = []

    def record(test_name, statistic, df1, df2, p_value):
        results.append({
            "test": test_name,
            "statistic": statistic,
            "df1": df1,
            "df2": df2,
            "p_value": p_value,
            "decision": (
                "reject_H0" if p_value < alpha else "fail_to_reject_H0"
            ),
        })

    # T1: One-sample t-test against 24 hours
    values = closed["resolution_hours"].to_numpy()

    n = len(values)
    mean_value = np.mean(values)
    sample_sd = np.std(values, ddof=1)

    t1 = (mean_value - 24) / (sample_sd / np.sqrt(n))
    df_t1 = n - 1
    p1 = 2 * stats.t.sf(abs(t1), df_t1)

    record("T1_one_sample", t1, df_t1, np.nan, p1)

    # T2: Weekday versus weekend (Welch standard error,
    # with the assignment's specified n1 + n2 - 2 df)
    data = closed.copy()
    data["created_at"] = pd.to_datetime(data["created_at"])

    data["day_type"] = np.where(
      data["created_at"].dt.day_of_week < 5,
        "weekday",
        "weekend",
    )

    weekday = data.loc[
        data["day_type"] == "weekday", "resolution_hours"
    ].to_numpy()

    weekend = data.loc[
        data["day_type"] == "weekend", "resolution_hours"
    ].to_numpy()

    n1, n2 = len(weekday), len(weekend)

    mean1, mean2 = np.mean(weekday), np.mean(weekend)
    var1, var2 = np.var(weekday, ddof=1), np.var(weekend, ddof=1)

    t2 = (mean1 - mean2) / np.sqrt(
        var1 / n1 + var2 / n2
    )

    df_t2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df_t2)

    record("T2_weekday_weekend", t2, df_t2, np.nan, p2)

    # T3: Paired t-test (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")

    differences = (
        agents["hours_before"] - agents["hours_after"]
    ).to_numpy()

    n3 = len(differences)
    mean_diff = np.mean(differences)
    sd_diff = np.std(differences, ddof=1)

    t3 = mean_diff / (sd_diff / np.sqrt(n3))
    df_t3 = n3 - 1
    p3 = 2 * stats.t.sf(abs(t3), df_t3)

    record("T3_paired", t3, df_t3, np.nan, p3)

    # T4: One-way ANOVA for four cities
    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

    city_groups = [
        closed.loc[
            closed["city"] == city, "resolution_hours"
        ].to_numpy()
        for city in cities
    ]

    f_stat, p4 = stats.f_oneway(*city_groups)

    total_n = sum(len(group) for group in city_groups)
    df_between = len(city_groups) - 1
    df_within = total_n - len(city_groups)

    record("T4_one_way_anova", f_stat, df_between, df_within, p4)

    # T5: Chi-square test of city versus ticket channel
    contingency = pd.crosstab(
        closed.loc[closed["city"].isin(cities), "city"],
        closed.loc[closed["city"].isin(cities), "channel"],
    )

    chi2_stat, p5, df_chi2, expected = stats.chi2_contingency(
        contingency,
        correction=False,
    )

    record("T5_city_channel_chi_square", chi2_stat, df_chi2, np.nan, p5)

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv",
        index=False,
    )

    return result


def confidence_intervals(closed):
    """Calculate 95% confidence intervals for the four metro cities."""

    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    records = []

    for city in cities:
        values = closed.loc[
            closed["city"] == city, "resolution_hours"
        ].to_numpy()

        n = len(values)
        mean_value = np.mean(values)
        sample_sd = np.std(values, ddof=1)

        critical_t = stats.t.ppf(0.975, df=n - 1)
        margin_error = critical_t * sample_sd / np.sqrt(n)

        records.append({
            "city": city,
            "n": n,
            "mean": mean_value,
            "ci_low": mean_value - margin_error,
            "ci_high": mean_value + margin_error,
        })

    result = pd.DataFrame(
        records,
        columns=["city", "n", "mean", "ci_low", "ci_high"],
    )

    result.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False,
    )

    return result


def error_rate_simulations(closed):
    """Simulate Type I error rates and power for the specified scenarios."""

    population = closed["resolution_hours"].to_numpy()
    population_mean = population.mean()

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]

    records = []

    for true_mean, sample_size in scenarios:

        # Shift the population to the required true mean
        shifted_population = (
            population + (true_mean - population_mean)
        )

        # Fresh generator for each scenario
        rng = np.random.default_rng(11)

        # Two-sided 5% critical t-value
        critical_t = stats.t.ppf(
            0.975,
            df=sample_size - 1,
        )

        rejected = 0

        for _ in range(2000):
            sample = rng.choice(
                shifted_population,
                size=sample_size,
                replace=True,
            )

            sample_mean = np.mean(sample)
            sample_sd = np.std(sample, ddof=1)

            t_statistic = (
                sample_mean - 24
            ) / (
                sample_sd / np.sqrt(sample_size)
            )

            if abs(t_statistic) > critical_t:
                rejected += 1

        rejection_rate = rejected / 2000

        records.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejection_rate,
        })

    result = pd.DataFrame(
        records,
        columns=["true_mean", "sample_size", "rejection_rate"],
    )

    result.to_csv(
        OUTPUT_DIR / "error_rates.csv",
        index=False,
    )

    return result


if __name__ == "__main__":
    main()
