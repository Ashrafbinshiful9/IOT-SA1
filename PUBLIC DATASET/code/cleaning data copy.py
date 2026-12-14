
import os
import glob
import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\test data"

OUTPUT_DIR = r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

HIGH_SPEED_THRESHOLD = 160.0
LONG_GAP_THRESHOLD = 300.0


# ==========================================
# 2. HAVERSINE DISTANCE
# ==========================================

def haversine_vectorized(lat1, lon1, lat2, lon2):

    earth_radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius * c


# ==========================================
# 3. READ ONE GEOLIFE PLT FILE
# ==========================================

def read_one_file(file_path):

    try:

        df = pd.read_csv(
            file_path,
            skiprows=6,
            header=None,
            names=[
                "latitude",
                "longitude",
                "unused",
                "altitude_feet",
                "excel_date",
                "date",
                "time"
            ]
        )

        if df.empty:
            return pd.DataFrame()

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
        df["elevation"] = df["altitude_feet"] * 0.3048

        # Combine date and time
        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str).str.strip()
            + " "
            + df["time"].astype(str).str.strip(),
            errors="coerce",
            utc=True
        )

        # Use relative path to reduce track ID collisions
        relative_path = os.path.relpath(
            file_path, DATA_PATH
        )

        df["track_id"] = relative_path.replace("\\", "/")

        df = df[
            [
                "track_id",
                "timestamp",
                "latitude",
                "longitude",
                "elevation"
            ]
        ]

        # Remove invalid coordinates and timestamps
        df = df.dropna(
            subset=[
                "timestamp",
                "latitude",
                "longitude"
            ]
        )

        # Geographic coordinate validation
        df = df[
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        ]

        return df

    except Exception as e:

        print(f"Error reading {file_path}: {e}")

        return pd.DataFrame()


# ==========================================
# 4. LOAD ALL PLT FILES
# ==========================================

def load_data():

    all_files = glob.glob(
        os.path.join(DATA_PATH, "**", "*.plt"),
        recursive=True
    )

    print(f"\nFound {len(all_files)} PLT files.")

    all_data = []

    for file_path in all_files:

        df = read_one_file(file_path)

        if not df.empty:

            all_data.append(df)

            print(
                f"Loaded {len(df)} points: "
                f"{os.path.basename(file_path)}"
            )

    if not all_data:

        raise ValueError(
            "No valid PLT data found. Check DATA_PATH."
        )

    combined_data = pd.concat(
        all_data,
        ignore_index=True
    )

    return combined_data


# ==========================================
# 5. CLEANING AND FEATURE ENGINEERING
# ==========================================

def clean_and_feature_engineer(data):

    df = data.copy()

    df = df.sort_values(
        ["track_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("track_id", sort=False)

    # Previous GPS point
    df["previous_latitude"] = grouped["latitude"].shift(1)
    df["previous_longitude"] = grouped["longitude"].shift(1)
    df["previous_timestamp"] = grouped["timestamp"].shift(1)
    df["previous_elevation"] = grouped["elevation"].shift(1)

    # Time difference
    df["time_delta_sec"] = (
        df["timestamp"] - df["previous_timestamp"]
    ).dt.total_seconds()

    # First point in each trajectory
    df["first_point_flag"] = (
        df["previous_timestamp"].isna()
    )

    # Invalid time intervals
    df["invalid_time_flag"] = (
        df["time_delta_sec"].le(0)
        & ~df["first_point_flag"]
    )

    # Long recording gaps
    df["long_gap_flag"] = (
        df["time_delta_sec"] > LONG_GAP_THRESHOLD
    )

    # Distance between consecutive GPS points
    df["distance_km"] = haversine_vectorized(
        df["previous_latitude"],
        df["previous_longitude"],
        df["latitude"],
        df["longitude"]
    )

    # Set first-point distance to zero
    df.loc[
        df["first_point_flag"],
        "distance_km"
    ] = 0.0

    # Do not calculate speed across invalid intervals
    # or long recording gaps.
    valid_speed_interval = (
        (df["time_delta_sec"] > 0)
        & ~df["long_gap_flag"]
        & ~df["first_point_flag"]
    )

    df["speed_kmh"] = np.nan

    df.loc[
        valid_speed_interval,
        "speed_kmh"
    ] = (
        df.loc[valid_speed_interval, "distance_km"]
        / (
            df.loc[
                valid_speed_interval,
                "time_delta_sec"
            ] / 3600
        )
    )

    # First-point speed is zero
    df.loc[
        df["first_point_flag"],
        "speed_kmh"
    ] = 0.0

    # Elevation change
    df["elevation_change_m"] = (
        df["elevation"] - df["previous_elevation"]
    )

    df.loc[
        df["first_point_flag"],
        "elevation_change_m"
    ] = 0.0

    # Suspicious high-speed observations
    df["high_speed_flag"] = (
        df["speed_kmh"] > HIGH_SPEED_THRESHOLD
    )

    # Preserve original observations.
    # This is an investigation flag, not proof of spoofing.

    # Suspicious jump flag
    df["suspicious_jump_flag"] = (
        df["high_speed_flag"]
        & ~df["long_gap_flag"]
    )

    # Remove temporary columns
    df = df.drop(
        columns=[
            "previous_latitude",
            "previous_longitude",
            "previous_timestamp",
            "previous_elevation"
        ]
    )

    return df


# ==========================================
# 6. DATASET SUMMARY
# ==========================================

def dataset_summary(df):

    print("\n========== DATASET SUMMARY ==========")

    print("Total GPS points:", len(df))

    print(
        "Total trajectories:",
        df["track_id"].nunique()
    )

    print(
        "Average speed (km/h):",
        df["speed_kmh"].mean()
    )

    print(
        "Maximum speed (km/h):",
        df["speed_kmh"].max()
    )

    print(
        "Long recording gaps:",
        df["long_gap_flag"].sum()
    )

    print(
        "High-speed observations:",
        df["high_speed_flag"].sum()
    )

    print(
        "Suspicious GPS jumps:",
        df["suspicious_jump_flag"].sum()
    )

    print(
        "Invalid time intervals:",
        df["invalid_time_flag"].sum()
    )

    print("\nTime interval statistics:")

    print(
        df["time_delta_sec"].describe()
    )

    print("=====================================")


# ==========================================
# 7. SAVE INSPECTION REPORTS
# ==========================================

def save_inspection_reports(df):

    high_speed = df[
        df["high_speed_flag"]
    ].copy()

    long_gaps = df[
        df["long_gap_flag"]
    ].copy()

    invalid_times = df[
        df["invalid_time_flag"]
    ].copy()

    suspicious_jumps = df[
        df["suspicious_jump_flag"]
    ].copy()

    high_speed.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "high_speed_observations.csv"
        ),
        index=False
    )

    long_gaps.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "long_recording_gaps.csv"
        ),
        index=False
    )

    invalid_times.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "invalid_time_intervals.csv"
        ),
        index=False
    )

    suspicious_jumps.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "suspicious_gps_jumps.csv"
        ),
        index=False
    )

    print("\nInspection reports saved.")


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\nStarting GPS data processing...")

    # Load data
    gps_data = load_data()

    print(
        "\nTotal loaded GPS points:",
        len(gps_data)
    )

    # Feature engineering
    cleaned_data = clean_and_feature_engineer(
        gps_data
    )

    # Summary
    dataset_summary(cleaned_data)

    # Save main dataset
    output_file = os.path.join(
        OUTPUT_DIR,
        "gps_cleaned_features.csv"
    )

    cleaned_data.to_csv(
        output_file,
        index=False
    )

    # Save inspection reports
    save_inspection_reports(cleaned_data)

    print("\n[*] Processing completed.")

    print("[*] Output saved to:")
    print(output_file)
