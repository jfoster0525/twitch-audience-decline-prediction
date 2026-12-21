-- Store longitudinal observations for the permanent streamer cohort
CREATE TABLE IF NOT EXISTS stream_observations (
    streamer_id VARCHAR NOT NULL,
    viewer_group VARCHAR NOT NULL,
    stream_id VARCHAR,
    user_login VARCHAR,
    user_name VARCHAR,
    game_id VARCHAR,
    game_name VARCHAR,
    viewer_count BIGINT,
    stream_started_at TIMESTAMPTZ,
    language VARCHAR,
    stream_duration_minutes DOUBLE,
    snapshot_time TIMESTAMPTZ NOT NULL,
    observation_status VARCHAR NOT NULL,

    -- Prevent duplicate observations for the same streamer and timestamp
    PRIMARY KEY (streamer_id, snapshot_time),

    -- Enforce valid viewer counts and observation classifications
    CHECK (viewer_count >= 0),
    CHECK (observation_status IN (
        'observed_live',
        'not_returned',
        'returned_invalid'
    ))
);