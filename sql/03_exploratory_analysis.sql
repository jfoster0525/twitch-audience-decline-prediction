-- Compare streaming activity and viewership across baseline viewer groups
SELECT
    viewer_group,
    COUNT(DISTINCT streamer_id) AS unique_streamers,
    COUNT(DISTINCT stream_id) AS unique_broadcasts,
    COUNT(*) AS total_observations,

    COUNT(*) FILTER (
        WHERE observation_status = 'observed_live'
    ) AS live_observations,

    -- Calculate the percentage of observations with a valid live stream
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE observation_status = 'observed_live'
        ) / COUNT(*),
        2
    ) AS live_observation_pct,

    -- Calculate viewership statistics using valid live observations
    ROUND(AVG(viewer_count), 2) AS avg_viewers,
    MEDIAN(viewer_count) AS median_viewers,
    MIN(viewer_count) AS min_viewers,
    MAX(viewer_count) AS max_viewers

FROM stream_observations
GROUP BY viewer_group
ORDER BY CASE viewer_group
    WHEN 'Small' THEN 1
    WHEN 'Medium' THEN 2
    WHEN 'Large' THEN 3
    WHEN 'Major' THEN 4
END;

-- Findings:
-- Major streamers had the highest live observation rate at 56.17%,
-- while large streamers had the lowest at 34.29%.
-- Mean viewership exceeded median viewership across all four groups,
-- suggesting right-skewed viewership distributions.
-- Current viewer counts sometimes exceeded initial group boundaries,
-- reinforcing the distinction between baseline and current viewership.