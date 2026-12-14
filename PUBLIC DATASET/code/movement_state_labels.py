
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_driving_features_v2.csv"
)

OUTPUT_FILE = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_movement_labels.csv"
)

# --------------------------------------------------
# INITIAL EXPERIMENTAL THRESHOLDS
# --------------------------------------------------

STATIONARY_MAX_SPEED = 3.0
STATIONARY_MIN_DURATION = 30.0

SLOW_MAX_SPEED = 30.0
CRUISING_MAX_SPEED = 120.0

MAX_CONTINUOUS_GAP = 300.0

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "user_id",
    "track_id",
    "interval_id",
    "timestamp",
    "speed_kmh",
    "time_delta_sec",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Parse timestamps and speed values
df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce", utc=True
)

df["speed_kmh"] = pd.to_numeric(
    df["speed_kmh"], errors="coerce"
)

df["time_delta_sec"] = pd.to_numeric(
    df["time_delta_sec"], errors="coerce"
)

# Keep original row order for the final output
df["_original_order"] = np.arange(len(df))

# --------------------------------------------------
# INITIALISE MOVEMENT LABELS
# --------------------------------------------------

df["movement_state"] = "Uncertain"

# Assign labels for speeds above the stationary range
df.loc[
    (df["speed_kmh"] > STATIONARY_MAX_SPEED)
    & (df["speed_kmh"] <= SLOW_MAX_SPEED),
    "movement_state",
] = "Slow_Traffic"

df.loc[
    (df["speed_kmh"] > SLOW_MAX_SPEED)
    & (df["speed_kmh"] <= CRUISING_MAX_SPEED),
    "movement_state",
] = "Cruising"

df.loc[
    df["speed_kmh"] > CRUISING_MAX_SPEED,
    "movement_state",
] = "Review"

# --------------------------------------------------
# IDENTIFY CONTINUOUS STATIONARY PERIODS
# --------------------------------------------------

group_columns = ["user_id", "track_id", "interval_id"]

df = df.sort_values(
    group_columns + ["timestamp"]
).copy()

for _, group in df.groupby(
    group_columns, sort=False, dropna=False
):

    stationary_run = []
    run_start_time = None
    previous_index = None

    for index, row in group.iterrows():

        speed = row["speed_kmh"]
        timestamp = row["timestamp"]
        time_delta = row["time_delta_sec"]

        # A recording gap or invalid time breaks continuity
        gap_detected = (
            pd.isna(time_delta)
            or time_delta <= 0
            or time_delta > MAX_CONTINUOUS_GAP
        )

        if gap_detected:
            stationary_run = []
            run_start_time = None
            previous_index = None

        # Missing speed or invalid timestamp:
        # cannot establish continuous stationary movement
        if pd.isna(speed) or pd.isna(timestamp):
            stationary_run = []
            run_start_time = None
            previous_index = None
            continue

        # Start or continue a low-speed run
        if speed <= STATIONARY_MAX_SPEED:

            if not stationary_run:
                stationary_run = [index]
                run_start_time = timestamp

            else:
                stationary_run.append(index)

            previous_index = index

            duration = (
                timestamp - run_start_time
            ).total_seconds()

            # Once the run reaches 30 seconds,
            # label every observation in that run Stationary
            if duration >= STATIONARY_MIN_DURATION:
                df.loc[
                    stationary_run, "movement_state"
                ] = "Stationary"

        else:
            # A higher-speed observation ends the low-speed run
            stationary_run = []
            run_start_time = None
            previous_index = None

# --------------------------------------------------
# ADD LABEL INFORMATION
# --------------------------------------------------

df["label_rule"] = (
    "Initial heuristic movement-state labels; "
    "not independently verified ground truth"
)

# Restore original row order
df = df.sort_values("_original_order")

df = df.drop(columns=["_original_order"])

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nMOVEMENT STATE LABELLING COMPLETED")
print("----------------------------------")

print(f"Total observations: {len(df):,}")

print("\nMovement state distribution:")

counts = df["movement_state"].value_counts()

for label, count in counts.items():
    percentage = count / len(df) * 100
    print(
        f"{label}: {count:,} "
        f"({percentage:.2f}%)"
    )

print("\nOutput saved to:")
print(OUTPUT_FILE)
