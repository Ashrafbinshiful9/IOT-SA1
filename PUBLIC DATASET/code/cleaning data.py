
import os
import glob
import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_ROOT = r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\GPS_Project_Data"

# Change only this value when selecting another user
USER_ID = "175"

USER_FOLDER = os.path.join(DATA_ROOT, USER_ID)
TRAJECTORY_PATH = os.path.join(USER_FOLDER, "Trajectory")
LABELS_PATH = os.path.join(USER_FOLDER, "labels.txt")

OUTPUT_DIR = os.path.join(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output",
    USER_ID
)

HIGH_SPEED_THRESHOLD = 160.0
LONG_GAP_THRESHOLD = 300.0


# ==========================================
# 2. DISTANCE CALCULATION
# ==========================================

def haversine_vectorized(lat1, lon1, lat2, lon2):

    earth_radius_km = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius_km * c


# ==========================================
# 3. READ ONE PLT FILE
# ==========================================

def read_one_file(file_path):

    columns = [
        "latitude",
        "longitude",
        "reserved",
        "altitude_feet",
        "excel_date",
        "date",
        "time"
    ]

    try:
        df = pd.read_csv(
            file_path,
            skiprows=6,
            header=None,
            names=columns
        )

        df["latitude"] = pd.to_numeric(
            df["latitude"], errors="coerce"
        )

        df["longitude"] = pd.to_numeric(
            df["longitude"], errors="coerce"
        )

        df["altitude_feet"] = pd.to_numeric(
            df["altitude_feet"], errors="coerce"
        )

        # Convert altitude from feet to metres
        df["elevation_m"] = df["altitude_feet"] * 0.3048

        # Combine date and time
        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str) + " " +
            df["time"].astype(str),
            errors="coerce",
            utc=True
        )

        # Identify the trajectory
        df["track_id"] = os.path.splitext(
            os.path.relpath(file_path, TRAJECTORY_PATH)
        )[0]

        df = df.dropna(
            subset=["latitude", "longitude", "timestamp"]
        )

        # Validate GPS coordinates
        df = df[
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        ]

        return df[
            [
                "track_id",
                "latitude",
                "longitude",
                "elevation_m",
                "timestamp"
            ]
        ]

    except Exception as error:
        print(f"Error reading {file_path}: {error}")
        return pd.DataFrame()


# ==========================================
# 4. LOAD ALL TRAJECTORY FILES
# ==========================================

def load_data():

    print(f"\nProcessing GeoLife user: {USER_ID}")

    if not os.path.isdir(TRAJECTORY_PATH):
        raise FileNotFoundError(
            f"Trajectory folder not found: {TRAJECTORY_PATH}"
        )

    files = glob.glob(
        os.path.join(TRAJECTORY_PATH, "**", "*.plt"),
        recursive=True
    )

    print(f"Found {len(files)} PLT files.")

    if not files:
        raise ValueError("No PLT files were found.")

    all_data = []

    for file_path in files:

        df = read_one_file(file_path)

        if not df.empty:
            all_data.append(df)
            print(
                f"Loaded {os.path.basename(file_path)}: "
                f"{len(df)} points"
            )

    if not all_data:
        raise ValueError("No valid GPS points were loaded.")

    combined = pd.concat(all_data, ignore_index=True)

    print(f"\nTotal GPS points loaded: {len(combined)}")

    return combined


# ==========================================
# 5. LOAD TRANSPORTATION LABELS
# ==========================================

def load_labels():

    if not os.path.isfile(LABELS_PATH):
        print("\nNo labels.txt found.")
        print("All points will be marked as unlabelled.")
        return pd.DataFrame()

    labels = pd.read_csv(
        LABELS_PATH,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=[
            "start_date",
            "start_time",
            "end_date",
            "end_time",
            "transport_mode"
        ],
        engine="python"
    )

    labels["start_timestamp"] = pd.to_datetime(
        labels["start_date"] + " " + labels["start_time"],
        errors="coerce",
        utc=True
    )

    labels["end_timestamp"] = pd.to_datetime(
        labels["end_date"] + " " + labels["end_time"],
        errors="coerce",
        utc=True
    )

    labels = labels.dropna(
        subset=["start_timestamp", "end_timestamp", "transport_mode"]
    )

    labels = labels[
        labels["end_timestamp"] >= labels["start_timestamp"]
    ].copy()

    labels["transport_mode"] = (
        labels["transport_mode"].astype(str).str.lower()
    )

    print(f"\nLoaded {len(labels)} labelled time intervals.")

    print("\nTransportation modes found:")
    print(labels["transport_mode"].value_counts())

    return labels


# ==========================================
# 6. MATCH GPS POINTS TO LABELS
# ==========================================

def assign_labels(df, labels):

    df = df.copy()

    df["transport_mode"] = "unlabelled"

    if labels.empty:
        return df

    # Match each GPS timestamp to its labelled time interval
    for _, label in labels.iterrows():

        mask = (
            (df["timestamp"] >= label["start_timestamp"])
            & (df["timestamp"] <= label["end_timestamp"])
        )

        # Avoid silently overwriting overlapping intervals
        already_labelled = df["transport_mode"] != "unlabelled"

        if (mask & already_labelled).any():
            print(
                "Warning: overlapping label intervals detected. "
                "Existing labels retained."
            )

        df.loc[
            mask & ~already_labelled,
            "transport_mode"
        ] = label["transport_mode"]

    return df


# ==========================================
# 7. FEATURE ENGINEERING
# ==========================================

def clean_and_feature_engineer(df):

    df = df.copy()

    df = df.sort_values(
        ["track_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("track_id", sort=False)

    # Previous GPS point
    df["prev_latitude"] = grouped["latitude"].shift(1)
    df["prev_longitude"] = grouped["longitude"].shift(1)
    df["prev_timestamp"] = grouped["timestamp"].shift(1)
    df["prev_elevation"] = grouped["elevation_m"].shift(1)

    # Time difference
    df["time_delta_sec"] = (
        df["timestamp"] - df["prev_timestamp"]
    ).dt.total_seconds()

    df["first_point_flag"] = (
        df["prev_timestamp"].isna()
    ).astype(int)

    # Invalid and long intervals
    df["invalid_time_flag"] = (
        (df["time_delta_sec"] <= 0)
        & (df["first_point_flag"] == 0)
    ).astype(int)

    df["long_gap_flag"] = (
        df["time_delta_sec"] > LONG_GAP_THRESHOLD
    ).fillna(False).astype(int)

    # Distance between consecutive points
    df["distance_km"] = haversine_vectorized(
        df["prev_latitude"],
        df["prev_longitude"],
        df["latitude"],
        df["longitude"]
    )

    df.loc[
        df["first_point_flag"] == 1,
        "distance_km"
    ] = 0

    # Speed
    df["speed_kmh"] = np.nan

    valid_interval = (
        (df["time_delta_sec"] > 0)
        & (df["long_gap_flag"] == 0)
        & (df["first_point_flag"] == 0)
    )

    df.loc[valid_interval, "speed_kmh"] = (
        df.loc[valid_interval, "distance_km"]
        / (df.loc[valid_interval, "time_delta_sec"] / 3600)
    )

    df.loc[
        df["first_point_flag"] == 1,
        "speed_kmh"
    ] = 0

    # Elevation change
    df["elevation_change_m"] = (
        df["elevation_m"] - df["prev_elevation"]
    )

    df.loc[
        df["first_point_flag"] == 1,
        "elevation_change_m"
    ] = 0

    # Potentially suspicious movement
    df["high_speed_flag"] = (
        df["speed_kmh"] > HIGH_SPEED_THRESHOLD
    ).fillna(False).astype(int)

    df["suspicious_jump_flag"] = (
        (df["high_speed_flag"] == 1)
        & (df["long_gap_flag"] == 0)
    ).astype(int)

    # Remove temporary columns
    df = df.drop(
        columns=[
            "prev_latitude",
            "prev_longitude",
            "prev_timestamp",
            "prev_elevation"
        ]
    )

    return df


# ==========================================
# 8. DATASET SUMMARY
# ==========================================

def dataset_summary(df):

    print("\n========== DATASET SUMMARY ==========")

    print("User ID:", USER_ID)
    print("Total GPS points:", len(df))
    print("Total trajectories:", df["track_id"].nunique())

    print(
        "Average speed:",
        round(df["speed_kmh"].mean(), 2),
        "km/h"
    )

    print(
        "Maximum speed:",
        round(df["speed_kmh"].max(), 2),
        "km/h"
    )

    print("Long recording gaps:", df["long_gap_flag"].sum())
    print("High-speed observations:", df["high_speed_flag"].sum())
    print("Suspicious GPS jumps:", df["suspicious_jump_flag"].sum())
    print("Invalid time intervals:", df["invalid_time_flag"].sum())

    print("\nLabel distribution:")
    print(df["transport_mode"].value_counts(dropna=False))

    print("\nTime interval statistics:")
    print(df["time_delta_sec"].describe())


# ==========================================
# 9. SAVE OUTPUT FILES
# ==========================================

def save_reports(df):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df.to_csv(
        os.path.join(OUTPUT_DIR, "gps_cleaned_labelled.csv"),
        index=False
    )

    df[df["high_speed_flag"] == 1].to_csv(
        os.path.join(OUTPUT_DIR, "high_speed_observations.csv"),
        index=False
    )

    df[df["long_gap_flag"] == 1].to_csv(
        os.path.join(OUTPUT_DIR, "long_recording_gaps.csv"),
        index=False
    )

    df[df["invalid_time_flag"] == 1].to_csv(
        os.path.join(OUTPUT_DIR, "invalid_time_intervals.csv"),
        index=False
    )

    df[df["suspicious_jump_flag"] == 1].to_csv(
        os.path.join(OUTPUT_DIR, "suspicious_gps_jumps.csv"),
        index=False
    )

    print("\nOutput files saved to:")
    print(OUTPUT_DIR)


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

def main():

    print("Starting GeoLife GPS processing...")

    gps_data = load_data()

    labels = load_labels()

    gps_data = assign_labels(gps_data, labels)

    gps_data = clean_and_feature_engineer(gps_data)

    dataset_summary(gps_data)

    save_reports(gps_data)

    print("\nProcessing completed successfully!")


if __name__ == "__main__":
    main()
