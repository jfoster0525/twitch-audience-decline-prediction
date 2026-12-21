-- Generate historical and future observations within each broadcast
WITH stream_history AS (
    SELECT
        *,

        LAG(viewer_count, 1) OVER broadcast_window
            AS viewers_5m_ago,

        LAG(viewer_count, 3) OVER broadcast_window
            AS viewers_15m_ago,

        LAG(snapshot_time, 1) OVER broadcast_window
            AS previous_snapshot_time,

        LAG(snapshot_time, 3) OVER broadcast_window
            AS historical_snapshot_time,

        LEAD(viewer_count, 3) OVER broadcast_window
            AS future_viewer_count,

        LEAD(snapshot_time, 3) OVER broadcast_window
            AS future_snapshot_time,

        -- Calculate rolling viewership statistics from past data
        AVG(viewer_count) OVER rolling_window
            AS rolling_avg_viewers,

        STDDEV_POP(viewer_count) OVER rolling_window
            AS rolling_viewer_volatility

    FROM stream_observations
    WHERE observation_status = 'observed_live'

    WINDOW
        broadcast_window AS (
            PARTITION BY streamer_id, stream_id
            ORDER BY snapshot_time
        ),

        rolling_window AS (
            PARTITION BY streamer_id, stream_id
            ORDER BY snapshot_time
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        )
),

-- Verify that historical and future timestamps match intended intervals
valid_intervals AS (
    SELECT
        *
    FROM stream_history
    WHERE viewer_count > 0

      AND EXTRACT(EPOCH FROM (
          snapshot_time - previous_snapshot_time
      )) / 60.0 BETWEEN 4 AND 6

      AND EXTRACT(EPOCH FROM (
          snapshot_time - historical_snapshot_time
      )) / 60.0 BETWEEN 14 AND 16

      AND EXTRACT(EPOCH FROM (
          future_snapshot_time - snapshot_time
      )) / 60.0 BETWEEN 14 AND 16
)

-- Construct the final feature set and prediction target
SELECT
    streamer_id,
    stream_id,
    snapshot_time,
    future_snapshot_time,
    viewer_group,
    game_name,
    language,
    viewer_count,
    stream_duration_minutes,

    viewers_5m_ago,
    viewers_15m_ago,

    -- Normalize recent viewership changes as percentages
    ROUND(
        100.0 * (viewer_count - viewers_5m_ago)
        / NULLIF(viewers_5m_ago, 0),
        2
    ) AS viewer_change_5m_pct,

    ROUND(
        100.0 * (viewer_count - viewers_15m_ago)
        / NULLIF(viewers_15m_ago, 0),
        2
    ) AS viewer_change_15m_pct,

    ROUND(rolling_avg_viewers, 2) AS rolling_avg_viewers,
    ROUND(rolling_viewer_volatility, 2) AS rolling_viewer_volatility,

    -- Extract temporal predictors
    EXTRACT(HOUR FROM snapshot_time) AS hour_utc,
    EXTRACT(DOW FROM snapshot_time) AS day_of_week,

    -- Future viewership is used only to construct the target
    CASE
        WHEN future_viewer_count <= viewer_count * 0.85
            THEN 1
        ELSE 0
    END AS audience_decline

FROM valid_intervals
ORDER BY snapshot_time, streamer_id;