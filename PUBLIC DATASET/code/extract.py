
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

DATA_ROOT = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\dataset"
)


OUTPUT_DIR = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output"
)

# Five users with the most labelled driving intervals
USER_IDS = ["163", "128", "153", "115", "075"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. READ TRANSPORTATION LABELS
# --------------------------------------------------

def load_driving_labels(user_id):

    labels_file = DATA_ROOT / user_id / "labels.txt"

    if not labels_file.exists():
        print(f"WARNING: No labels.txt for user {user_id}")
        return pd.DataFrame()

    labels = pd.read_csv(
        labels_file,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=[
            "start_date",
            "start_time",
            "end_date",
            "end_time",
            "transport_mode"
        ]
    )

    labels["transport_mode"] = (
        labels["transport_mode"].astype(str).str.lower().str.strip()
    )

    # Keep only car and taxi intervals
    labels = labels[
        labels["transport_mode"].isin(["car", "taxi"])
    ].copy()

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
        subset=["start_timestamp", "end_timestamp"]
    )

    labels = labels[
        labels["end_timestamp"] >= labels["start_timestamp"]
    ].copy()

    labels["user_id"] = user_id

    labels = labels.reset_index(drop=True)

    labels["interval_id"] = [
        f"{user_id}_{i:04d}" for i in range(len(labels))
    ]

    return labels


# --------------------------------------------------
# 3. READ GEO LIFE PLT FILE
# --------------------------------------------------

def read_plt_file(file_path, user_id):

    columns = [
        "latitude",
        "longitude",
        "unused",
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

        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            errors="coerce",
            utc=True
        )

        # Convert feet to metres.
        # GeoLife uses -777 for invalid altitude.
        df["elevation_m"] = df["altitude_feet"].where(
            df["altitude_feet"] != -777
        ) * 0.3048

        # Remove invalid coordinates and timestamps
        df = df.dropna(
            subset=["latitude", "longitude", "timestamp"]
        )

        df = df[
            df["latitude"].between(-90, 90)
            & df["longitude"].between(-180, 180)
        ].copy()

        df["user_id"] = user_id
        df["track_id"] = (
            user_id + "/" + file_path.stem
        )

        return df

    except Exception as error:
        print(f"Could not read {file_path}: {error}")
        return pd.DataFrame()


# --------------------------------------------------
# 4. MATCH GPS POINTS TO DRIVING INTERVALS
# --------------------------------------------------

all_driving_points = []
all_interval_reports = []

for user_id in USER_IDS:

    print(f"\nProcessing user {user_id}...")

    trajectory_folder = DATA_ROOT / user_id / "Trajectory"

    if not trajectory_folder.exists():
        print(f"WARNING: Trajectory folder missing for {user_id}")
        continue

    labels = load_driving_labels(user_id)

    if labels.empty:
        print(f"No car/taxi labels found for user {user_id}")
        continue

    plt_files = list(trajectory_folder.rglob("*.plt"))

    print("PLT files found:", len(plt_files))
    print("Driving intervals found:", len(labels))

    user_points = []

    for file_path in plt_files:

        gps = read_plt_file(file_path, user_id)

        if gps.empty:
            continue

        # Track which interval each GPS point belongs to.
        # A point will only be assigned once.
        gps["interval_id"] = None
        gps["driving_mode_original"] = None

        for _, interval in labels.iterrows():

            mask = (
                gps["timestamp"].between(
                    interval["start_timestamp"],
                    interval["end_timestamp"],
                    inclusive="both"
                )
                & gps["interval_id"].isna()
            )

            matched_count = int(mask.sum())

            all_interval_reports.append({
                "user_id": user_id,
                "interval_id": interval["interval_id"],
                "transport_mode": interval["transport_mode"],
                "start_timestamp": interval["start_timestamp"],
                "end_timestamp": interval["end_timestamp"],
                "track_id": (
                    gps["track_id"].iloc[0]
                    if matched_count > 0 else None
                ),
                "matched_points": matched_count
            })

            if matched_count > 0:
                gps.loc[mask, "interval_id"] = interval["interval_id"]
                gps.loc[mask, "driving_mode_original"] = (
                    interval["transport_mode"]
                )

        # Keep only GPS points matched to car/taxi intervals
        matched_points = gps[
            gps["interval_id"].notna()
        ].copy()

        if not matched_points.empty:

            matched_points["driving_label"] = "driving"

            user_points.append(matched_points)

    if user_points:
        user_result = pd.concat(user_points, ignore_index=True)
        all_driving_points.append(user_result)

        print("Matched GPS points:", len(user_result))
    else:
        print("No GPS points matched for this user.")


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

if all_driving_points:

    final_data = pd.concat(
        all_driving_points,
        ignore_index=True
    )

    final_data = final_data.sort_values(
        ["user_id", "track_id", "timestamp"]
    )

    final_data.to_csv(
        OUTPUT_DIR / "geolife_driving_points.csv",
        index=False
    )

    print("\nDRIVING DATASET SUMMARY")
    print("-----------------------")

    print("Total GPS points:", len(final_data))
    print("Users:", final_data["user_id"].nunique())
    print("Trajectories:", final_data["track_id"].nunique())

    print("\nPoints by user:")
    print(final_data.groupby("user_id").size())

    print("\nPoints by original driving mode:")
    print(final_data["driving_mode_original"].value_counts())

else:
    print("\nNo driving GPS points were matched.")

# Save interval matching report
if all_interval_reports:

    report = pd.DataFrame(all_interval_reports)

    report.to_csv(
        OUTPUT_DIR / "driving_interval_match_report.csv",
        index=False
    )

    print("\nINTERVAL MATCHING SUMMARY")
    print("-------------------------")

    print("Total intervals checked:", len(report))
    print(
        "Intervals with GPS points:",
        (report["matched_points"] > 0).sum()
    )
    print(
        "Intervals without GPS points:",
        (report["matched_points"] == 0).sum()
    )

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nProcessing completed.")
