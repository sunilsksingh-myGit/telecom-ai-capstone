
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def chart_city_bar(tickets):
    """Show mean resolution hours for the four metro cities."""

    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

    closed = tickets.copy()
    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"], errors="coerce"
    )

    city_data = (
        closed[
            closed["city"].isin(cities)
            & closed["resolution_hours"].notna()
        ]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(cities)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    city_data.plot(kind="bar", ax=ax)

    ax.set_title("2026 Mean Resolution Hours by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)
    ax.legend_.remove() if ax.get_legend() else None

    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets):
    """Show the distribution of closed-ticket resolution hours."""

    values = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    ).dropna()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(values, bins=20, edgecolor="black")

    ax.set_title("2026 Distribution of Resolution Hours")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    fig.tight_layout()

    return fig


def chart_corr_heatmap(features):
    """Show the correlation matrix of numeric subscriber features."""

    numeric = features.select_dtypes(include="number")

    # Subscriber IDs are identifiers, not analytical features.
    numeric = numeric.drop(
        columns=["subscriber_id"],
        errors="ignore"
    )

    correlation = numeric.corr()

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.heatmap(
        correlation,
        annot=False,
        cmap="coolwarm",
        center=0,
        ax=ax
    )

    ax.set_title("2026 Subscriber Feature Correlation Matrix")

    fig.tight_layout()

    return fig
