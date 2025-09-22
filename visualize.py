"""Generate exploratory visualisations for the churn dataset."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from data_cleaning import RAW_DATA_PATH, clean_data, load_raw_data
from feature_engineering import add_derived_features

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
PLOT_PATH = REPORTS_DIR / "churn_exploration.png"


def create_visualisations(output_path: Path = PLOT_PATH) -> Path:
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df = clean_data(raw_df)
    enriched_df = add_derived_features(clean_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(ncols=2, figsize=(12, 5))

    churn_rate = (
        enriched_df.groupby("age_group")["churned"].mean().reindex(
            ["young", "established", "experienced", "retiring"],
            fill_value=0,
        )
    )
    axes[0].bar(churn_rate.index.astype(str), churn_rate.values, color="#1f77b4")
    axes[0].set_title("Churn rate by age group")
    axes[0].set_ylabel("Churn rate")
    axes[0].set_xlabel("Age group")
    axes[0].set_ylim(0, 1)

    scatter = axes[1].scatter(
        enriched_df["income"],
        enriched_df["purchases_last_month"],
        c=enriched_df["churned"],
        cmap="coolwarm",
        alpha=0.7,
        edgecolors="k",
    )
    axes[1].set_title("Purchases vs. Income")
    axes[1].set_xlabel("Annual income")
    axes[1].set_ylabel("Purchases last month")
    legend = axes[1].legend(
        *scatter.legend_elements(),
        title="Churned",
        loc="upper left",
    )
    axes[1].add_artist(legend)

    fig.suptitle("Customer churn exploration", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def main() -> None:
    output_path = create_visualisations()
    print(f"Saved plots to {output_path}")


if __name__ == "__main__":
    main()
