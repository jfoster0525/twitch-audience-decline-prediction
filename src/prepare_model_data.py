import duckdb
import pandas as pd
from pathlib import Path


# Define source database and modeling dataset paths
project_root = Path(__file__).resolve().parents[1]

database_path = project_root / "data" / "raw" / "twitch_project.duckdb"
feature_query_path = project_root / "sql" / "05_feature_engineering.sql"
output_path = project_root / "data" / "processed" / "modeling_dataset.parquet"


def load_features():
    """Retrieve engineered features from the DuckDB database."""

    query = feature_query_path.read_text(encoding="utf-8")

    with duckdb.connect(
        str(database_path),
        read_only=True
    ) as connection:

        connection.execute("SET TimeZone = 'UTC'")
        features = connection.execute(query).df()

    return features


def validate_features(features):
    """Assess modeling data quality before training."""

    if features.empty:
        raise ValueError("The modeling dataset is empty.")

    # Ensure each streamer observation is unique
    duplicate_count = features.duplicated(
        subset=["streamer_id", "snapshot_time"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError("Duplicate modeling observations detected.")

    # Verify the binary classification target
    if not features["audience_decline"].isin([0, 1]).all():
        raise ValueError("Invalid classification targets detected.")

    print("\nDataset dimensions:")
    print(features.shape)

    print("\nColumn data types:")
    print(features.dtypes)

    # Identify missing feature values requiring preprocessing
    missing_values = features.isna().sum()

    print("\nMissing values:")
    print(missing_values[missing_values > 0])

    # Assess target class imbalance
    target_summary = pd.DataFrame({
        "count": features["audience_decline"].value_counts(),
        "percentage": (
            features["audience_decline"]
            .value_counts(normalize=True) * 100
        ).round(2)
    }).sort_index()

    print("\nTarget distribution:")
    print(target_summary)

    print("\nObservation period:")
    print("Start:", features["snapshot_time"].min())
    print("End:", features["snapshot_time"].max())


def export_features(features):
    """Save the validated modeling dataset in Parquet format."""

    # Use an in-memory connection to avoid locking the source database
    with duckdb.connect(":memory:") as connection:
        connection.from_df(features).write_parquet(
            str(output_path),
            overwrite=True
        )

    print(f"\nModeling dataset saved to: {output_path}")


if __name__ == "__main__":

    features = load_features()
    validate_features(features)
    export_features(features)