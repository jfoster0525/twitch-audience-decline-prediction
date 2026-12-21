import pandas as pd


def validate_stream_data(stream_df):

    stream_df = stream_df.copy()

    initial_count = len(stream_df)

    # Validate viewer counts
    stream_df["viewer_count"] = pd.to_numeric(
        stream_df["viewer_count"],
        errors="coerce"
    )

    valid_viewers = (
        stream_df["viewer_count"].notna() &
        (stream_df["viewer_count"] >= 0) &
        (stream_df["viewer_count"] % 1 == 0)
    )

    # Validate identifiers
    valid_ids = (
        stream_df["streamer_id"].notna() &
        stream_df["stream_id"].notna()
    )

    # Validate timestamps
    stream_df["stream_started_at"] = pd.to_datetime(
        stream_df["stream_started_at"],
        utc=True,
        errors="coerce"
    )

    stream_df["snapshot_time"] = pd.to_datetime(
        stream_df["snapshot_time"],
        utc=True,
        errors="coerce"
    )

    valid_timestamps = (
        stream_df["stream_started_at"].notna() &
        stream_df["snapshot_time"].notna() &
        (stream_df["snapshot_time"] >=
         stream_df["stream_started_at"])
    )

    # Remove invalid observations
    stream_df = stream_df[
        valid_viewers &
        valid_ids &
        valid_timestamps
    ].copy()

    invalid_count = initial_count - len(stream_df)

    # Remove duplicate observations
    before_duplicates = len(stream_df)

    stream_df = stream_df.drop_duplicates(
        subset=["stream_id", "snapshot_time"]
    )

    duplicate_count = before_duplicates - len(stream_df)

    validation_report = {
        "initial_records": initial_count,
        "invalid_records": invalid_count,
        "duplicate_records": duplicate_count,
        "valid_records": len(stream_df)
    }

    return stream_df, validation_report