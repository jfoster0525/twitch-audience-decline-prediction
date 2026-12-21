import matplotlib.pyplot as plt
import seaborn as sns

from split_data import load_modeling_data, project_root


# Configure visualization paths and consistent styling
figures_path = project_root / "figures"

sns.set_theme(style="whitegrid")

twitch_purple = "#9146FF"


def plot_decline_by_group(features):
    """Compare observed audience decline rates across viewer groups."""

    group_order = ["Small", "Medium", "Large", "Major"]

    decline_rates = (
        features.groupby("viewer_group")["audience_decline"]
        .mean()
        .reindex(group_order) * 100
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(
        decline_rates.index,
        decline_rates.values,
        color=twitch_purple
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)

    ax.set_title("Audience Decline Rate by Viewer Group")
    ax.set_xlabel("Baseline Viewer Group")
    ax.set_ylabel("Decline Rate (%)")
    ax.set_ylim(0, decline_rates.max() * 1.2 + 1)

    fig.tight_layout()
    fig.savefig(figures_path / "decline_by_group.png", dpi=300)

    plt.close(fig)


def plot_viewer_momentum(features):
    """Compare recent viewer changes across target classes."""

    plot_data = features.copy()

    plot_data["target_label"] = plot_data["audience_decline"].map({
        0: "No Decline",
        1: "Decline"
    })

    fig, ax = plt.subplots(figsize=(8, 6))

    # Hide extreme outliers for readability without removing data
    sns.boxplot(
        data=plot_data,
        x="target_label",
        y="viewer_change_5m_pct",
        order=["No Decline", "Decline"],
        color=twitch_purple,
        showfliers=False,
        ax=ax
    )

    ax.axhline(0, linestyle="--", color="gray")

    ax.set_title("Recent Viewership Momentum by Future Outcome")
    ax.set_xlabel("Audience Decline Within 15 Minutes")
    ax.set_ylabel("Five-Minute Viewership Change (%)")

    fig.text(
        0.5, 0.01,
        "Extreme outliers hidden for visualization.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(figures_path / "viewer_momentum.png", dpi=300)

    plt.close(fig)


if __name__ == "__main__":

    # Use the same modeling dataset employed during evaluation
    features = load_modeling_data()

    plot_decline_by_group(features)
    plot_viewer_momentum(features)

    print("\nExploratory visualizations saved successfully.")