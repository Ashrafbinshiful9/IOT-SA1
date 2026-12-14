
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_FILE = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_movement_labels.csv"
)

OUTPUT_DIR = INPUT_FILE.parent

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nMOVEMENT LABEL VALIDATION")
print("=" * 50)

print(f"Total observations: {len(df):,}")
print(f"Columns found: {len(df.columns)}")

# Find movement label column
possible_labels = [
    "movement_state",
    "movement_label",
    "movement_class",
    "label"
]

label_col = next(
    (c for c in possible_labels if c in df.columns),
    None
)

if label_col is None:
    raise ValueError(
        "Movement label column not found. "
        f"Available columns: {list(df.columns)}"
    )

print(f"Label column: {label_col}")

# --------------------------------------------------
# 1. CHECK LABEL DISTRIBUTION
# --------------------------------------------------

print("\n1. MOVEMENT STATE DISTRIBUTION")

distribution = df[label_col].value_counts(dropna=False)

for label, count in distribution.items():
    percentage = count / len(df) * 100
    print(f"{label}: {count:,} ({percentage:.2f}%)")

# --------------------------------------------------
# 2. CHECK LABELS BY USER
# --------------------------------------------------

print("\n2. LABEL DISTRIBUTION BY USER")

if "user_id" in df.columns:
    user_distribution = pd.crosstab(
        df["user_id"],
        df[label_col],
        normalize="index"
    ) * 100

    print(user_distribution.round(2))

    user_distribution.to_csv(
        OUTPUT_DIR / "validation_labels_by_user.csv"
    )

# --------------------------------------------------
# 3. CHECK MISSING VALUES
# --------------------------------------------------

print("\n3. MISSING VALUES")

important_columns = [
    "latitude",
    "longitude",
    "timestamp",
    "speed_kmh",
    "time_delta_sec",
    "distance_m",
    label_col
]

for col in important_columns:
    if col in df.columns:
        missing = df[col].isna().sum()
        print(f"{col}: {missing:,} missing")

# --------------------------------------------------
# 4. CHECK LABEL-SPEED CONSISTENCY
# --------------------------------------------------

print("\n4. LABEL-SPEED CONSISTENCY")

if "speed_kmh" in df.columns:

    speed = pd.to_numeric(df["speed_kmh"], errors="coerce")

    checks = {
        "Stationary": (speed > 3),
        "Slow_Traffic": ((speed <= 3) | (speed > 30)),
        "Cruising": ((speed <= 30) | (speed > 120)),
        "Review": (speed <= 120)
    }

    for label, condition in checks.items():
        mask = df[label_col].astype(str) == label
        conflicts = (mask & condition & speed.notna()).sum()

        print(
            f"{label} speed conflicts: {conflicts:,}"
        )

# --------------------------------------------------
# 5. CHECK GPS QUALITY FLAGS
# --------------------------------------------------

print("\n5. GPS QUALITY CHECKS")

for col in ["recording_gap_flag", "gps_jump_flag"]:
    if col in df.columns:
        count = df[col].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        ).sum()

        print(f"{col}: {count:,}")

# --------------------------------------------------
# 6. CHECK MOVEMENT STATE TRANSITIONS
# --------------------------------------------------

print("\n6. MOVEMENT STATE TRANSITIONS")

group_columns = [
    c for c in ["user_id", "track_id", "interval_id"]
    if c in df.columns
]

if group_columns:

    sort_columns = group_columns.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
            utc=True
        )
        sort_columns.append("timestamp")

    df = df.sort_values(sort_columns)

    df["previous_state"] = (
        df.groupby(group_columns)[label_col].shift(1)
    )

    transitions = df[
        df["previous_state"].notna()
        & (df["previous_state"] != df[label_col])
    ]

    print(f"Total state transitions: {len(transitions):,}")

    transition_table = pd.crosstab(
        transitions["previous_state"],
        transitions[label_col]
    )

    print(transition_table)

    transition_table.to_csv(
        OUTPUT_DIR / "validation_state_transitions.csv"
    )

# --------------------------------------------------
# 7. SAVE VALIDATION SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({
    "movement_state": distribution.index.astype(str),
    "observations": distribution.values
})

summary["percentage"] = (
    summary["observations"] / len(df) * 100
)

summary.to_csv(
    OUTPUT_DIR / "validation_label_summary.csv",
    index=False
)

print("\n" + "=" * 50)
print("VALIDATION COMPLETED")
print("Reports saved in:", OUTPUT_DIR)
print("=" * 50)

