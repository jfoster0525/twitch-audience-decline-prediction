import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score
)

from split_data import project_root


# Define prediction and visualization paths
predictions_path = (
    project_root / "data" / "processed" / "test_predictions.csv"
)

figures_path = project_root / "figures"

sns.set_theme(style="whitegrid")

twitch_purple = "#9146FF"


def plot_confusion_matrix(y_true, y_pred):
    """Visualize correct classifications and prediction errors."""

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["No Decline", "Decline"],
        yticklabels=["No Decline", "Decline"],
        ax=ax
    )

    ax.set_title("Random Forest - Test Confusion Matrix")
    ax.set_xlabel("Predicted Classification")
    ax.set_ylabel("Actual Classification")

    fig.tight_layout()
    fig.savefig(
        figures_path / "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)


def plot_precision_recall(y_true, scores, y_pred):
    """Evaluate performance across classification thresholds."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, scores
    )

    average_precision = average_precision_score(y_true, scores)
    prevalence = y_true.mean()

    # Calculate the selected threshold's operating point
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    selected_precision = tp / (tp + fp) if tp + fp else 0
    selected_recall = tp / (tp + fn) if tp + fn else 0

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.step(
        recall,
        precision,
        where="post",
        color=twitch_purple,
        label=f"Random Forest (AP = {average_precision:.3f})"
    )

    ax.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        label=f"Baseline = {prevalence:.3f}"
    )

    ax.scatter(
        selected_recall,
        selected_precision,
        color="red",
        zorder=5,
        label="Selected Threshold"
    )

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figures_path / "precision_recall_curve.png",
        dpi=300
    )

    plt.close(fig)


def plot_roc_curve(y_true, scores):
    """Visualize classification discrimination performance."""

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, scores
    )

    roc_auc = roc_auc_score(y_true, scores)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        color=twitch_purple,
        linewidth=2,
        label=f"Random Forest (AUC = {roc_auc:.3f})"
    )

    # Display the random-classifier performance benchmark
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    ax.set_title("Receiver Operating Characteristic Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(
        figures_path / "roc_curve.png",
        dpi=300
    )

    plt.close(fig)


if __name__ == "__main__":

    # Load previously saved testing predictions
    predictions = pd.read_csv(predictions_path)

    y_true = predictions["audience_decline"]
    y_pred = predictions["predicted_decline"]
    scores = predictions["predicted_score"]

    plot_confusion_matrix(y_true, y_pred)
    plot_precision_recall(y_true, scores, y_pred)
    plot_roc_curve(y_true, scores)

    print("\nAll model performance visualizations saved successfully.")