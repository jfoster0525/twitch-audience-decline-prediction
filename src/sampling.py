import pandas as pd


def select_streamer_cohort(stream_df, per_group=50):

    stream_df = stream_df.copy()

    # Prevent duplicate streamers
    stream_df = stream_df.drop_duplicates(
        subset="streamer_id"
    )

    # Categorize streamers by audience size
    stream_df["viewer_group"] = pd.cut(
        stream_df["viewer_count"],
        bins=[0, 100, 1000, 10000, float("inf")],
        labels=["Small", "Medium", "Large", "Major"],
        right=False
    )

    sampled_groups = []

    # Randomly sample from each audience group
    for group, group_df in stream_df.groupby(
        "viewer_group", observed=True
    ):

        sample_size = min(per_group, len(group_df))

        sampled_group = group_df.sample(
            n=sample_size,
            random_state=42
        )

        sampled_groups.append(sampled_group)

    if not sampled_groups:
        return stream_df.iloc[0:0]

    cohort = pd.concat(
        sampled_groups,
        ignore_index=True
    )

    return cohort