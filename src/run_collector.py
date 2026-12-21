import time
import logging
import requests

from track_cohort import collect_cohort_snapshot
from store_data import store_snapshot, project_root


# Configure persistent logging for collection monitoring
log_path = project_root / "data" / "raw" / "collection.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def run_collector(interval_minutes=5):
    """Continuously collect and store streamer cohort snapshots."""

    interval_seconds = interval_minutes * 60

    logger.info("Starting automated Twitch data collection")

    try:
        while True:
            collection_start = time.monotonic()

            try:
                # Retrieve, validate, and store the latest cohort snapshot
                snapshot, report = collect_cohort_snapshot()
                database_summary = store_snapshot(snapshot)

                live_count = snapshot["observation_status"].eq(
                    "observed_live"
                ).sum()

                total_records = database_summary["total_records"].iloc[0]
                total_snapshots = database_summary["total_snapshots"].iloc[0]

                # Record collection quality and database growth
                logger.info(
                    "Snapshot stored | Live: %s | Invalid: %s | "
                    "Total records: %s | Snapshots: %s",
                    live_count,
                    report["invalid_records"],
                    total_records,
                    total_snapshots
                )

            except requests.RequestException as error:
                # Skip failed API requests rather than storing false observations
                logger.error("API request failed: %s", error)

            # Account for processing time to maintain collection intervals
            elapsed = time.monotonic() - collection_start
            sleep_time = max(0, interval_seconds - elapsed)

            time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Data collection stopped manually")


if __name__ == "__main__":
    run_collector(interval_minutes=5)