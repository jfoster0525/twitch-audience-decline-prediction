-- Summarize data quality and observation coverage for each snapshot
WITH snapshot_quality AS (
    SELECT
        snapshot_time,
        COUNT(*) AS total_records,
        COUNT(DISTINCT streamer_id) AS unique_streamers,
        COUNT(*) FILTER (
            WHERE observation_status = 'observed_live'
        ) AS live_records,
        COUNT(*) FILTER (
            WHERE observation_status = 'not_returned'
        ) AS unavailable_records,
        COUNT(*) FILTER (
            WHERE observation_status = 'returned_invalid'
        ) AS invalid_records
    FROM stream_observations
    GROUP BY snapshot_time
),

-- Measure elapsed time between consecutive snapshots
collection_intervals AS (
    SELECT
        *,
        EXTRACT(EPOCH FROM (
            snapshot_time - LAG(snapshot_time) OVER (
                ORDER BY snapshot_time
            )
        )) / 60.0 AS gap_minutes
    FROM snapshot_quality
)

-- Evaluate overall collection completeness and consistency
SELECT
    COUNT(*) AS total_snapshots,
    SUM(total_records) AS total_records,
    SUM(live_records) AS live_records,
    SUM(unavailable_records) AS unavailable_records,
    SUM(invalid_records) AS invalid_records,
    MIN(unique_streamers) AS min_streamers_per_snapshot,
    MAX(unique_streamers) AS max_streamers_per_snapshot,
    ROUND(AVG(gap_minutes), 2) AS average_gap_minutes,
    ROUND(MAX(gap_minutes), 2) AS maximum_gap_minutes,
    COUNT(*) FILTER (
        WHERE gap_minutes > 6
    ) AS extended_collection_gaps
FROM collection_intervals;

-- Findings:
-- All 56 snapshots preserved the complete 161-member cohort.
-- Live observations accounted for 39.84% of collected records.
-- No invalid records or collection gaps exceeding six minutes were detected.
-- The average collection interval was 4.88 minutes.