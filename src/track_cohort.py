import pandas as pd
from pathlib import Path

from twitch_api import (
    get_access_token,
    get_streams_by_ids,
    prepare_stream_data
)

from data_validation import validate_stream_data


# Locate the permanent streamer cohort
cohort_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "streamer_cohort.csv"
)


def collect_cohort_snapshot():
    """Collect and validate one observation per cohort member."""

    # Preserve streamer IDs as strings
    cohort = pd.read_csv(
        cohort_path,
        dtype={"streamer_id": str}
    )

    streamer_ids = cohort["streamer_id"].tolist()

    # Retrieve current streams for the permanent cohort
    access_token = get_access_token()
    streams = get_streams_by_ids(access_token, streamer_ids)

    snapshot_time = pd.Timestamp.now(tz="UTC")

    returned_ids = {stream["user_id"] for stream in streams}

    # Prepare and validate returned stream records
    if streams:
        stream_df = prepare_stream_data(streams, snapshot_time)
        valid_df, report = validate_stream_data(stream_df)
    else:
        # Preserve the expected columns when no streams are returned
        valid_df = cohort.drop(columns="viewer_group").iloc[:0].copy()

        report = {
            "initial_records": 0,
            "invalid_records": 0,
            "duplicate_records": 0,
            "valid_records": 0
        }

    # Retain every cohort member using a left join
    snapshot = cohort[["streamer_id", "viewer_group"]].merge(
        valid_df.drop(columns="snapshot_time"),
        on="streamer_id",
        how="left",
        validate="one_to_one"
    )

    # Assign a common observation timestamp
    snapshot["snapshot_time"] = snapshot_time

    # Distinguish missing streams from invalid and valid observations
    snapshot["observation_status"] = "not_returned"

    snapshot.loc[
        snapshot["streamer_id"].isin(returned_ids),
        "observation_status"
    ] = "returned_invalid"

    snapshot.loc[
        snapshot["stream_id"].notna(),
        "observation_status"
    ] = "observed_live"

    return snapshot, report


if __name__ == "__main__":

    snapshot, report = collect_cohort_snapshot()

    print("\nSnapshot dimensions:")
    print(snapshot.shape)

    print("\nValidation report:")
    print(report)

    print("\nObservation status:")
    print(snapshot["observation_status"].value_counts())

    print("\nFirst five observations:")
    print(snapshot.head().to_string(index=False))