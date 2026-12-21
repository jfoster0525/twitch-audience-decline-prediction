import pandas as pd
from pathlib import Path

from twitch_api import (
    get_access_token,
    get_paginated_streams,
    prepare_stream_data
)

from sampling import select_streamer_cohort
from data_validation import validate_stream_data

def collect_snapshot(max_pages=10):
    access_token = get_access_token()

    snapshot_time = pd.Timestamp.now(tz="UTC")

    streams = get_paginated_streams(
        access_token,
        max_pages=max_pages
    )

    stream_df = prepare_stream_data(streams, snapshot_time)

    valid_df, validation_report = validate_stream_data(stream_df)

    return valid_df, validation_report

if __name__ == "__main__":
    stream_df, report = collect_snapshot(max_pages=50)

    print("\nDataset dimensions:")
    print(stream_df.shape)

    print("\nValidation report:")
    print(report)

    print("\nViewer count summary:")
    print(stream_df["viewer_count"].describe())

    viewer_groups = pd.cut(
        stream_df["viewer_count"],
        bins=[0, 100, 1000, 10000, float("inf")],
        labels=["Small", "Medium", "Large", "Major"],
        right=False
    )

    print("\nAvailable streamers by viewer group:")
    print(viewer_groups.value_counts(sort=False))

    cohort = select_streamer_cohort(
        stream_df,
        per_group=50
    )

    print("\nSelected cohort dimensions:")
    print(cohort.shape)

    print("\nSelected streamers by viewer group:")
    print(cohort["viewer_group"].value_counts(sort=False))

    print("\nUnique streamers:")
    print(cohort["streamer_id"].nunique())

    # Define the permanent cohort file path
    cohort_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "raw"
        / "streamer_cohort.csv"
    )

    # Save the cohort without overwriting an existing cohort
    cohort.to_csv(cohort_path, index=False, mode="x")

    print(f"\nCohort saved to: {cohort_path}")