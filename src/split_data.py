import duckdb
import pandas as pd
from pathlib import Path


# Locate the processed modeling dataset
project_root = Path(__file__).resolve().parents[1]

dataset_path = (
    project_root / "data" / "processed" / "modeling_dataset.parquet"
)


def load_modeling_data():
    """Load the processed dataset and preserve chronological order."""

    with duckdb.connect(":memory:") as connection:

        connection.execute("SET TimeZone = 'UTC'")

        features = connection.read_parquet(
            str(dataset_path)
        ).df()

    return features.sort_values("snapshot_time").reset_index(drop=True)


def chronological_split(features):
    """Create chronological training, validation, and testing datasets."""

    # Split using unique timestamps to keep each snapshot together
    timestamps = (
        features["snapshot_time"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    validation_start = timestamps.iloc[int(len(timestamps) * 0.60)]
    test_start = timestamps.iloc[int(len(timestamps) * 0.80)]

    # Exclude training labels that extend into the validation period
    train = features[
        (features["snapshot_time"] < validation_start)
        & (features["future_snapshot_time"] < validation_start)
    ].copy()

    # Exclude validation labels that extend into the testing period
    validation = features[
        (features["snapshot_time"] >= validation_start)
        & (features["snapshot_time"] < test_start)
        & (features["future_snapshot_time"] < test_start)
    ].copy()

    # Preserve the latest observations for final model evaluation
    test = features[
        features["snapshot_time"] >= test_start
    ].copy()

    return train, validation, test


def summarize_split(name, dataset):
    """Summarize observation coverage and target distribution."""

    print(f"\n{name} dataset:")
    print("Observations:", len(dataset))
    print("Decline events:", dataset["audience_decline"].sum())
    print(
        "Decline percentage:",
        round(dataset["audience_decline"].mean() * 100, 2)
    )
    print("Start:", dataset["snapshot_time"].min())
    print("End:", dataset["snapshot_time"].max())


if __name__ == "__main__":

    features = load_modeling_data()

    train, validation, test = chronological_split(features)

    summarize_split("Training", train)
    summarize_split("Validation", validation)
    summarize_split("Testing", test)

    # Report observations removed to prevent target leakage
    excluded = len(features) - (
        len(train) + len(validation) + len(test)
    )

    print("\nObservations excluded:", excluded)