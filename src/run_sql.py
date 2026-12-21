import duckdb
from pathlib import Path


# Define paths to the database and SQL scripts
project_root = Path(__file__).resolve().parents[1]

database_path = project_root / "data" / "raw" / "twitch_project.duckdb"
sql_directory = project_root / "sql"


def run_sql(filename):
    """Execute a SQL analysis file and display its results."""

    sql_path = sql_directory / filename
    query = sql_path.read_text(encoding="utf-8")

    # Use read-only access to protect the collected dataset
    with duckdb.connect(
        str(database_path),
        read_only=True
    ) as connection:

        connection.execute("SET TimeZone = 'UTC'")

        results = connection.execute(query).df()

        print(f"\nResults: {filename}")
        # Display dataset dimensions and preview the first observations
        print("\nDataset dimensions:", results.shape)
        print(results.head(5).to_string(index=False))


if __name__ == "__main__":
    run_sql("05_feature_engineering.sql")