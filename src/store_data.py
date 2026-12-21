import duckdb
from pathlib import Path

from track_cohort import collect_cohort_snapshot


# Define project paths for the database and SQL schema
project_root = Path(__file__).resolve().parents[1]

database_path = project_root / "data" / "raw" / "twitch_project.duckdb"

schema_path = project_root / "sql" / "01_create_tables.sql"


def store_snapshot(snapshot):
    """Insert a validated cohort snapshot into DuckDB."""

    snapshot = snapshot.copy()

    # Preserve integer viewer counts while allowing missing values
    snapshot["viewer_count"] = snapshot["viewer_count"].astype("Int64")

    with duckdb.connect(str(database_path)) as connection:

        # Standardize database timestamps to UTC
        connection.execute("SET TimeZone = 'UTC'")

        # Initialize the database schema if necessary
        connection.execute(schema_path.read_text(encoding="utf-8"))

        # Register the DataFrame as a temporary queryable relation
        connection.register("snapshot_df", snapshot)

        # Match columns by name and prevent duplicate observations
        connection.execute("""
            INSERT INTO stream_observations BY NAME
            SELECT *
            FROM snapshot_df
            ON CONFLICT DO NOTHING
        """)

        # Retrieve cumulative database statistics
        database_summary = connection.execute("""
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT streamer_id) AS unique_streamers,
                COUNT(DISTINCT snapshot_time) AS total_snapshots
            FROM stream_observations
        """).df()

    return database_summary


if __name__ == "__main__":

    # Collect a fresh snapshot of the permanent cohort
    snapshot, report = collect_cohort_snapshot()

    database_summary = store_snapshot(snapshot)

    print("\nValidation report:")
    print(report)

    print("\nDatabase summary:")
    print(database_summary.to_string(index=False))