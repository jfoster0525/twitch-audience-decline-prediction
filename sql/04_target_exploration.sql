-- Identify future viewership within the same broadcast
WITH future_observations AS (
    SELECT
        streamer_id,
        stream_id,
        viewer_group,
        snapshot_time,
        viewer_count,

        LEAD(viewer_count, 3) OVER (
            PARTITION BY streamer_id, stream_id
            ORDER BY snapshot_time
        ) AS future_viewer_count,

        LEAD(snapshot_time, 3) OVER (
            PARTITION BY streamer_id, stream_id
            ORDER BY snapshot_time
        ) AS future_snapshot_time

    FROM stream_observations
    WHERE observation_status = 'observed_live'
),

-- Retain observations with a valid prediction horizon
eligible_observations AS (
    SELECT
        *,
        EXTRACT(EPOCH FROM (
            future_snapshot_time - snapshot_time
        )) / 60.0 AS prediction_horizon_minutes

    FROM future_observations

    -- Exclude zero denominators and observations without future data
    WHERE viewer_count > 0
      AND future_viewer_count IS NOT NULL
),

-- Generate the binary audience decline target
labeled_observations AS (
    SELECT
        *,
        CASE
            WHEN future_viewer_count <= viewer_count * 0.85
                THEN 1
            ELSE 0
        END AS audience_decline

    FROM eligible_observations

    -- Allow minor deviations from the intended 15-minute horizon
    WHERE prediction_horizon_minutes BETWEEN 14 AND 16
)

-- Evaluate target distribution across viewer groups
SELECT
    viewer_group,
    COUNT(*) AS eligible_observations,
    SUM(audience_decline) AS decline_events,
    COUNT(*) - SUM(audience_decline) AS non_decline_events,
    ROUND(AVG(audience_decline) * 100, 2) AS decline_pct

FROM labeled_observations
GROUP BY viewer_group
ORDER BY CASE viewer_group
    WHEN 'Small' THEN 1
    WHEN 'Medium' THEN 2
    WHEN 'Large' THEN 3
    WHEN 'Major' THEN 4
END;

-- Findings:
-- Audience decline events represented 6.11% of eligible observations,
-- indicating substantial target class imbalance.
-- Observed decline rates decreased across successive viewer groups,
-- although the major group contained relatively few decline events.
-- Accuracy alone would be insufficient for model evaluation.