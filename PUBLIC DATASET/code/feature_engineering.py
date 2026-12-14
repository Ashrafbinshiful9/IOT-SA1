
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1"
)

INPUT_FILE = (
    BASE_DIR / "output" / "geolife_driving_points.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "output" / "geolife_driving_features_v2.csv"
)

MAX_GAP_SECONDS = 300
GPS_JUMP_SPEED_KMH = 160


# --------------------------------------------------
# 2. DISTANCE CALCULATION
# --------------------------------------------------

def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371000

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    return earth_radius * (
        2 * np.arcsin(np.sqrt(a))
    )


# --------------------------------------------------
# 3. BEARING CALCULATION
# --------------------------------------------------

def calculate_bearing(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lon = lon2 - lon1

    x = np.sin(delta_lon) * np.cos(lat2)

    y = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2)
        * np.cos(delta_lon)
    )

    bearing = np.degrees(np.arctan2(x, y))

    return (bearing + 360) % 360


# --------------------------------------------------
# 4. PROCESS EACH TRACK AND INTERVAL
# --------------------------------------------------

def process_group(group):

    group = group.copy()

    group["timestamp"] = pd.to_datetime(
        group["timestamp"],
        utc=True,
        errors="coerce"
    )

    group = (
        group.sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Time difference
    group["time_delta_sec"] = (
        group["timestamp"].diff().dt.total_seconds()
    )

    # Distance between consecutive recorded points
    previous_lat = group["latitude"].shift(1)
    previous_lon = group["longitude"].shift(1)

    group["distance_m"] = calculate_distance(
        previous_lat,
        previous_lon,
        group["latitude"],
        group["longitude"]
    )

    # Identify possible recording interruptions
    group["recording_gap_flag"] = (
        group["time_delta_sec"] > MAX_GAP_SECONDS
    )

    # Valid time interval for speed calculation
    valid_interval = (
        group["time_delta_sec"].gt(0)
        & group["time_delta_sec"].le(MAX_GAP_SECONDS)
    )

    group["speed_kmh"] = np.where(
        valid_interval,
        group["distance_m"]
        / group["time_delta_sec"] * 3.6,
        np.nan
    )

    # Acceleration
    speed_ms = group["speed_kmh"] / 3.6

    group["acceleration_mps2"] = (
        speed_ms.diff()
        / group["time_delta_sec"]
    )

    group.loc[
        ~valid_interval,
        "acceleration_mps2"
    ] = np.nan

    # Bearing
    group["bearing_deg"] = calculate_bearing(
        previous_lat,
        previous_lon,
        group["latitude"],
        group["longitude"]
    )

    group.loc[
        ~valid_interval,
        "bearing_deg"
    ] = np.nan

    # Elevation change
    group["elevation_change_m"] = (
        group["elevation_m"].diff()
    )

    # Rolling average speed
    group["rolling_speed_kmh"] = (
        group["speed_kmh"]
        .rolling(window=5, min_periods=2)
        .mean()
    )

    # Possible GPS jump
    group["gps_jump_flag"] = (
        group["speed_kmh"] > GPS_JUMP_SPEED_KMH
    )

    # Potential low-speed observation
    group["potential_stop"] = (
        group["speed_kmh"].between(
            0, 3, inclusive="both"
        )
    )

    # First point in each group
    group["first_point_flag"] = False

    if len(group) > 0:
        group.loc[0, "first_point_flag"] = True

    return group


# --------------------------------------------------
# 5. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("Starting improved feature engineering...")

    if not INPUT_FILE.exists():
        print("ERROR: Input file not found:")
        print(INPUT_FILE)
        return

    df = pd.read_csv(
        INPUT_FILE,
        dtype={
            "user_id": str,
            "track_id": str,
            "interval_id": str
        }
    )

    print("Original observations:", len(df))

    required = [
        "latitude",
        "longitude",
        "timestamp",
        "elevation_m",
        "user_id",
        "track_id",
        "interval_id"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        print("Missing columns:", missing)
        return

    for col in [
        "latitude",
        "longitude",
        "elevation_m"
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude",
            "timestamp",
            "user_id",
            "track_id",
            "interval_id"
        ]
    ).copy()

    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ].copy()

    print("Valid observations:", len(df))

    group_columns = [
        "user_id",
        "track_id",
        "interval_id"
    ]

    results = []

    print("Calculating features...")

    for _, group in df.groupby(
        group_columns,
        sort=False,
        dropna=False
    ):

        results.append(process_group(group))

    if not results:
        print("No valid GPS groups found.")
        return

    final_df = pd.concat(
        results,
        ignore_index=True
    )

    final_df = final_df.sort_values(
        [
            "user_id",
            "track_id",
            "interval_id",
            "timestamp"
        ]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # 6. SUMMARY
    # --------------------------------------------------

    print("\nIMPROVED FEATURE ENGINEERING COMPLETED")
    print("--------------------------------------")

    print(
        "Total observations:",
        len(final_df)
    )

    print(
        "Recording gaps:",
        int(final_df["recording_gap_flag"].sum())
    )

    print(
        "GPS jump flags:",
        int(final_df["gps_jump_flag"].sum())
    )

    print(
        "Potential stop observations:",
        int(final_df["potential_stop"].sum())
    )

    print(
        "Missing speed observations:",
        int(final_df["speed_kmh"].isna().sum())
    )

    print(
        "Average speed:",
        round(final_df["speed_kmh"].mean(), 2),
        "km/h"
    )

    print("\nSaved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
