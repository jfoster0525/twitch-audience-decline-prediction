import os
import requests
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

# Load Twitch API credentials
client_id = os.getenv("TWITCH_CLIENT_ID")
client_secret = os.getenv("TWITCH_CLIENT_SECRET")


def get_access_token():

    if not client_id or not client_secret:
        raise ValueError("Twitch API credentials are missing.")

    url = "https://id.twitch.tv/oauth2/token"

    payload = {
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials"
    }

    response = requests.post(url, data=payload, timeout=30)

    response.raise_for_status()

    token_data = response.json()

    return token_data["access_token"]

def get_live_streams(access_token, count=10):

    url = "https://api.twitch.tv/helix/streams"

    headers = {
        "Client-Id": client_id,
        "Authorization": f"Bearer {access_token}"
    }

    parameters = {
        "first": count
    }

    response = requests.get(
        url,
        headers=headers,
        params=parameters,
        timeout=30
    )

    response.raise_for_status()

    return response.json()["data"]

def get_paginated_streams(access_token, max_pages=3):

    url = "https://api.twitch.tv/helix/streams"

    headers = {
        "Client-Id": client_id,
        "Authorization": f"Bearer {access_token}"
    }

    all_streams = []
    cursor = None

    for page in range(max_pages):

        parameters = {"first": 100}

        if cursor is not None:
            parameters["after"] = cursor

        response = requests.get(
            url,
            headers=headers,
            params=parameters,
            timeout=30
        )

        response.raise_for_status()

        response_data = response.json()

        all_streams.extend(response_data["data"])

        cursor = response_data.get(
            "pagination", {}
        ).get("cursor")

        if not cursor:
            break

    return all_streams

def prepare_stream_data(streams, snapshot_time):

    stream_df = pd.DataFrame(streams)

    # Select relevant variables
    selected_columns = [
        "id",
        "user_id",
        "user_login",
        "user_name",
        "game_id",
        "game_name",
        "viewer_count",
        "started_at",
        "language"
    ]

    stream_df = stream_df.reindex(columns=selected_columns)

    # Rename identifiers for clarity
    stream_df = stream_df.rename(columns={
        "id": "stream_id",
        "user_id": "streamer_id",
        "started_at": "stream_started_at"
    })

    # Standardize timestamps
    stream_df["stream_started_at"] = pd.to_datetime(
        stream_df["stream_started_at"], utc=True
    )

    stream_df["snapshot_time"] = snapshot_time

    # Calculate elapsed broadcast duration
    stream_df["stream_duration_minutes"] = (
        stream_df["snapshot_time"] -
        stream_df["stream_started_at"]
    ).dt.total_seconds() / 60

    return stream_df

def get_streams_by_ids(access_token, streamer_ids):
    """Retrieve active streams for a fixed cohort of streamer IDs."""

    url = "https://api.twitch.tv/helix/streams"

    headers = {
        "Client-Id": client_id,
        "Authorization": f"Bearer {access_token}"
    }

    all_streams = []
    batch_size = 100

    # Split streamer IDs into batches based on the API limit
    for start in range(0, len(streamer_ids), batch_size):
        batch = streamer_ids[start:start + batch_size]

        params = {
            "user_id": batch,
            "first": 100
        }

        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=30
        )

        # Prevent failed API requests from being treated as missing streams
        response.raise_for_status()

        all_streams.extend(response.json()["data"])

    return all_streams

if __name__ == "__main__":

    access_token = get_access_token()

    streams = get_live_streams(access_token, count=10)

    snapshot_time = pd.Timestamp.now(tz="UTC")

    stream_df = prepare_stream_data(streams, snapshot_time)

    print("\nDataset dimensions:")
    print(stream_df.shape)

    print("\nData types:")
    print(stream_df.dtypes)

    print("\nFirst five observations:")
    print(stream_df[[
        "user_name",
        "game_name",
        "viewer_count",
        "stream_duration_minutes"
    ]].head().to_string(index=False))