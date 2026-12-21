import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import permutation_importance

from split_data import (
    load_modeling_data,
    chronological_split,
    project_root
)

from preprocessing import target_column


# Define model and output paths
model_path = project_root / "models" / "final_model.joblib"
figures_path = project_root / "figures"
processed_path = project_root / "data" / "processed"

sns.set_theme(style="whitegrid")


def calculate_feature_importance(model, X, y):
    """Measure predictive performance changes after permuting features."""

    # Evaluate importance using the original, unencoded predictors
    results = permutation_importance(
        model,
        X,
        y,
        scoring="average_precision",
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": results.importances_mean,
        "importance_std": results.importances_std
    })

    return importance.sort_values(
        "importance_mean",
        ascending=False
    )


def plot_feature_importance(importance):
    """Visualize permutation importance and its variability."""

    # Display the most important predictors at the top
    plot_data = importance.sort_values("importance_mean")

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        color="#9146FF",
        alpha=0.85,
        capsize=3
    )

    ax.axvline(0, color="gray", linestyle="--")

    ax.set_title("Random Forest - Permutation Feature Importance")
    ax.set_xlabel("Decrease in Average Precision")
    ax.set_ylabel("Predictor")

    fig.tight_layout()

    fig.savefig(
        figures_path / "feature_importance.png",
        dpi=300
    )

    plt.close(fig)


if __name__ == "__main__":

    # Load the fitted model and its original feature schema
    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    # Reproduce the original validation dataset
    features = load_modeling_data()
    train, validation, test = chronological_split(features)

    X_validation = validation[feature_columns]
    y_validation = validation[target_column]

    importance = calculate_feature_importance(
        model,
        X_validation,
        y_validation
    )

    print("\nPermutation feature importance:")
    print(importance.round(4).to_string(index=False))

    # Preserve numerical importance results
    importance.to_csv(
        processed_path / "feature_importance.csv",
        index=False
    )

    plot_feature_importance(importance)

    print("\nFeature importance visualization saved successfully.")

# Findings:
# Five-minute viewership change remained the strongest predictor,
# with a mean average precision decrease of 0.0386 when permuted.
# Stream duration and language also contributed predictive information.
# Historical viewership and baseline audience size provided additional
# context, while time-of-day and day-of-week showed no measurable
# permutation importance within the observed validation period.