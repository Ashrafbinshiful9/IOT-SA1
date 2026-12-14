from pathlib import Path

script = r'''from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(r"C:\Users\ASUS TUF F16\Desktop\ephin sa1")

PRIVATE_INPUT = (
    BASE_DIR / "private data" / "output" / "private_gps_points_combined.csv"
)
PUBLIC_MODEL_DIR = BASE_DIR / "output"
PRIVATE_OUTPUT_DIR = BASE_DIR / "private data" / "output"

RF_MODEL_FILE = PUBLIC_MODEL_DIR / "random_forest_model.pkl"

LSTM_MODEL_FILE = PUBLIC_MODEL_DIR / "lstm_movement_model.pt"
LSTM_PREPROCESS_FILE = PUBLIC_MODEL_DIR / "lstm_preprocessing.pkl"

CNN_MODEL_FILE = PUBLIC_MODEL_DIR / "cnn_1d_movement_model.pt"
CNN_PREPROCESS_FILE = PUBLIC_MODEL_DIR / "cnn_1d_preprocessing.pkl"

MAX_GAP_SECONDS = 300
GPS_JUMP_SPEED_KMH = 160
REVIEW_SPEED_KMH = 120
SEQUENCE_LENGTH = 20
SEQUENCE_STRIDE = 5

FEATURE_COLUMNS = [
    "elevation_m",
    "time_delta_sec",
    "distance_m",
    "speed_kmh",
    "acceleration_mps2",
    "bearing_deg",
    "elevation_change_m",
    "rolling_speed_kmh",
]

CLASS_NAMES = ["Stationary", "Slow_Traffic", "Cruising"]
DEVICE = torch.device("cpu")


# ============================================================
# 2. FEATURE ENGINEERING (MATCHES PUBLIC FEATURE SCRIPT)
# ============================================================

def calculate_distance(lat1, lon1, lat2, lon2):
    earth_radius = 6371000.0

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

    return earth_radius * (2 * np.arcsin(np.sqrt(a)))


def calculate_bearing(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lon = lon2 - lon1

    x = np.sin(delta_lon) * np.cos(lat2)
    y = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    )

    bearing = np.degrees(np.arctan2(x, y))
    return (bearing + 360) % 360


def engineer_one_group(group):
    group = group.copy()
    group = group.sort_values(
        ["timestamp_utc", "point_index"], kind="stable"
    ).reset_index(drop=True)

    group["time_delta_sec"] = (
        group["timestamp_utc"].diff().dt.total_seconds()
    )

    previous_lat = group["latitude"].shift(1)
    previous_lon = group["longitude"].shift(1)

    group["distance_m"] = calculate_distance(
        previous_lat,
        previous_lon,
        group["latitude"],
        group["longitude"],
    )

    valid_interval = (
        group["time_delta_sec"].gt(0)
        & group["time_delta_sec"].le(MAX_GAP_SECONDS)
    )

    group["recording_gap_flag"] = (
        group["time_delta_sec"] > MAX_GAP_SECONDS
    ).fillna(False)

    group["speed_kmh"] = np.where(
        valid_interval,
        group["distance_m"] / group["time_delta_sec"] * 3.6,
        np.nan,
    )

    speed_ms = group["speed_kmh"] / 3.6
    group["acceleration_mps2"] = (
        speed_ms.diff() / group["time_delta_sec"]
    )
    group.loc[~valid_interval, "acceleration_mps2"] = np.nan

    group["bearing_deg"] = calculate_bearing(
        previous_lat,
        previous_lon,
        group["latitude"],
        group["longitude"],
    )
    group.loc[~valid_interval, "bearing_deg"] = np.nan

    group["elevation_change_m"] = group["elevation_m"].diff()

    group["rolling_speed_kmh"] = (
        group["speed_kmh"].rolling(window=5, min_periods=2).mean()
    )

    group["gps_jump_flag"] = (
        group["speed_kmh"] > GPS_JUMP_SPEED_KMH
    ).fillna(False)

    group["invalid_time_difference_flag"] = (
        group["time_delta_sec"].le(0)
    ).fillna(False)

    group["invalid_coordinate_flag"] = (
        ~group["latitude"].between(-90, 90)
        | ~group["longitude"].between(-180, 180)
    )

    group["first_point_flag"] = False
    if len(group):
        group.loc[0, "first_point_flag"] = True

    return group


def engineer_private_features(df):
    required = [
        "recording_id", "segment_id", "point_index", "timestamp_utc",
        "latitude", "longitude", "elevation_m",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Private CSV is missing required columns: {missing}")

    for col in ["latitude", "longitude", "elevation_m", "point_index"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # timestamp_utc already contains UTC offsets in the supplied private CSV.
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True, errors="coerce", format="mixed"
    )

    df["_original_row_id"] = np.arange(len(df))

    valid = (
        df["timestamp_utc"].notna()
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["recording_id"].notna()
        & df["segment_id"].notna()
    )

    invalid_rows = int((~valid).sum())
    working = df.loc[valid].copy()

    results = []
    group_cols = ["recording_id", "segment_id"]

    for _, group in working.groupby(group_cols, sort=False, dropna=False):
        results.append(engineer_one_group(group))

    if not results:
        raise ValueError("No valid private GPS groups were available.")

    features = pd.concat(results, ignore_index=True)
    features = features.sort_values(
        ["recording_id", "segment_id", "timestamp_utc", "point_index"],
        kind="stable",
    ).reset_index(drop=True)

    print(f"Rows in source CSV: {len(df):,}")
    print(f"Rows with valid coordinates/timestamps/groups: {len(features):,}")
    print(f"Rows excluded from feature calculations: {invalid_rows:,}")

    return features


# ============================================================
# 3. MODEL ARCHITECTURES (MATCH TRAINING SCRIPTS)
# ============================================================

class MovementLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=32, number_of_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, number_of_classes)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


class CNN1D(nn.Module):
    def __init__(self, input_size=8, number_of_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_size, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, number_of_classes),
        )

    def forward(self, x):
        # Input: batch x sequence x features
        return self.features(x.transpose(1, 2))


def torch_load_checkpoint(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


# ============================================================
# 4. INFERENCE HELPERS
# ============================================================

def load_random_forest():
    if not RF_MODEL_FILE.exists():
        raise FileNotFoundError(f"Random Forest model not found: {RF_MODEL_FILE}")

    saved = joblib.load(RF_MODEL_FILE)
    if isinstance(saved, dict):
        model = saved["model"]
        model_features = saved.get("features", FEATURE_COLUMNS)
        model_classes = saved.get("classes", CLASS_NAMES)
    else:
        raise ValueError(
            "Unexpected Random Forest artifact. Expected the dictionary "
            "saved by train_random_forest.py."
        )

    return model, list(model_features), list(model_classes)


def load_deep_model(model_file, preprocess_file, model_type):
    if not model_file.exists():
        raise FileNotFoundError(f"{model_type} model not found: {model_file}")
    if not preprocess_file.exists():
        raise FileNotFoundError(
            f"{model_type} preprocessing file not found: {preprocess_file}"
        )

    prep = joblib.load(preprocess_file)
    checkpoint = torch_load_checkpoint(model_file)

    feature_columns = list(
        prep.get("feature_columns", checkpoint.get("feature_columns", FEATURE_COLUMNS))
    )
    class_names = list(
        prep.get("class_names", checkpoint.get("class_names", CLASS_NAMES))
    )
    sequence_length = int(
        prep.get(
            "sequence_length",
            checkpoint.get("sequence_length", SEQUENCE_LENGTH),
        )
    )

    if model_type == "LSTM":
        hidden_size = int(checkpoint.get("hidden_size", 32))
        model = MovementLSTM(
            input_size=len(feature_columns),
            hidden_size=hidden_size,
            number_of_classes=len(class_names),
        )
    else:
        model = CNN1D(
            input_size=len(feature_columns),
            number_of_classes=len(class_names),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, prep, feature_columns, class_names, sequence_length


def make_valid_runs(group, feature_columns):
    """Split one recording segment wherever training windows would be invalid."""
    group = group.sort_values(
        ["timestamp_utc", "point_index"], kind="stable"
    ).reset_index(drop=True)

    runs = []
    current = []

    for idx, row in group.iterrows():
        dt = row["time_delta_sec"]
        speed = row["speed_kmh"]
        valid = (
            pd.notna(dt)
            and dt > 0
            and dt <= MAX_GAP_SECONDS
            and pd.notna(speed)
            and speed <= REVIEW_SPEED_KMH
            and not bool(row["invalid_coordinate_flag"])
        )

        if not valid:
            if current:
                runs.append(group.loc[current].copy())
                current = []
            continue

        current.append(idx)

    if current:
        runs.append(group.loc[current].copy())

    return runs


def prepare_sequences(features, feature_columns, sequence_length, stride):
    sequences = []
    target_row_ids = []

    for _, group in features.groupby(
        ["recording_id", "segment_id"], sort=False, dropna=False
    ):
        runs = make_valid_runs(group, feature_columns)

        for run in runs:
            if len(run) < sequence_length:
                continue

            for start in range(0, len(run) - sequence_length + 1, stride):
                window = run.iloc[start:start + sequence_length]
                sequences.append(window[feature_columns].to_numpy(dtype=np.float64))
                target_row_ids.append(int(window.iloc[-1]["_original_row_id"]))

    if not sequences:
        return (
            np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32),
            np.array([], dtype=np.int64),
        )

    return np.asarray(sequences, dtype=np.float64), np.asarray(
        target_row_ids, dtype=np.int64
    )


def predict_deep_model(features, model, prep, feature_columns,
                       class_names, sequence_length, model_type):
    result = pd.DataFrame({
        "_original_row_id": features["_original_row_id"].astype(int)
    })
    result[f"{model_type.lower()}_prediction"] = None
    result[f"{model_type.lower()}_confidence"] = np.nan

    sequences, target_ids = prepare_sequences(
        features,
        feature_columns,
        sequence_length,
        SEQUENCE_STRIDE,
    )

    if len(sequences) == 0:
        print(f"{model_type}: no complete valid sequences were available.")
        return result, 0

    # The training scripts fit preprocessing on flattened training sequences.
    flat = sequences.reshape(-1, sequences.shape[-1])
    flat = prep["imputer"].transform(flat)
    flat = prep["scaler"].transform(flat)
    sequences_scaled = flat.reshape(sequences.shape).astype(np.float32)

    predictions = []
    confidences = []
    batch_size = 512

    model.eval()
    with torch.no_grad():
        for start in range(0, len(sequences_scaled), batch_size):
            batch = torch.tensor(
                sequences_scaled[start:start + batch_size],
                dtype=torch.float32,
                device=DEVICE,
            )
            logits = model(batch)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted = torch.max(probabilities, dim=1)

            predictions.extend(predicted.cpu().numpy().tolist())
            confidences.extend(confidence.cpu().numpy().tolist())

    prediction_names = [class_names[i] for i in predictions]

    predicted_df = pd.DataFrame({
        "_original_row_id": target_ids,
        f"{model_type.lower()}_prediction": prediction_names,
        f"{model_type.lower()}_confidence": confidences,
    })

    result = result.drop(
        columns=[
            f"{model_type.lower()}_prediction",
            f"{model_type.lower()}_confidence",
        ]
    ).merge(predicted_df, on="_original_row_id", how="left")

    return result, len(sequences)


# ============================================================
# 5. MAIN
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    PRIVATE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [
        PRIVATE_INPUT,
        RF_MODEL_FILE,
        LSTM_MODEL_FILE,
        LSTM_PREPROCESS_FILE,
        CNN_MODEL_FILE,
        CNN_PREPROCESS_FILE,
    ]
    missing_files = [str(p) for p in required_files if not p.exists()]
    if missing_files:
        raise FileNotFoundError(
            "The following required files were not found:\n"
            + "\n".join(missing_files)
        )

    print("=" * 65)
    print("PRIVATE GPS MODEL EVALUATION")
    print("=" * 65)
    print("Reading private GPS observations...")

    source_df = pd.read_csv(PRIVATE_INPUT, low_memory=False)
    features = engineer_private_features(source_df)

    # Save engineered private features for auditability.
    feature_output = PRIVATE_OUTPUT_DIR / "private_gps_features_for_models.csv"
    features.to_csv(feature_output, index=False)
    print(f"Saved engineered features: {feature_output}")

    # A model was trained without Review (>120 km/h) or Uncertain rows.
    # Restrict point-level RF inference to valid speed intervals in its
    # training label range; keep every source observation in final output.
    rf_eligible = (
        features["time_delta_sec"].gt(0)
        & features["time_delta_sec"].le(MAX_GAP_SECONDS)
        & features["speed_kmh"].notna()
        & features["speed_kmh"].le(REVIEW_SPEED_KMH)
        & ~features["invalid_coordinate_flag"]
    )

    final = features.copy()
    final["random_forest_prediction"] = None
    final["random_forest_confidence"] = np.nan
    final["lstm_prediction"] = None
    final["lstm_confidence"] = np.nan
    final["cnn_prediction"] = None
    final["cnn_confidence"] = np.nan

    print("\nLoading Random Forest...")
    rf_model, rf_features, rf_classes = load_random_forest()

    missing_rf_features = [c for c in rf_features if c not in final.columns]
    if missing_rf_features:
        raise ValueError(
            f"Private features missing Random Forest inputs: {missing_rf_features}"
        )

    if rf_eligible.any():
        rf_X = final.loc[rf_eligible, rf_features]
        rf_pred = rf_model.predict(rf_X)
        final.loc[rf_eligible, "random_forest_prediction"] = rf_pred

        if hasattr(rf_model, "predict_proba"):
            rf_prob = rf_model.predict_proba(rf_X)
            final.loc[rf_eligible, "random_forest_confidence"] = rf_prob.max(axis=1)

    print(f"Random Forest predictions: {int(rf_eligible.sum()):,}")

    print("\nLoading LSTM...")
    lstm_model, lstm_prep, lstm_features, lstm_classes, lstm_seq_len = (
        load_deep_model(
            LSTM_MODEL_FILE,
            LSTM_PREPROCESS_FILE,
            "LSTM",
        )
    )
    lstm_results, lstm_count = predict_deep_model(
        features, lstm_model, lstm_prep, lstm_features,
        lstm_classes, lstm_seq_len, "LSTM",
    )
    final = final.drop(
        columns=["lstm_prediction", "lstm_confidence"]
    ).merge(lstm_results, on="_original_row_id", how="left")
    print(f"LSTM sequences evaluated: {lstm_count:,}")

    print("\nLoading 1D-CNN...")
    cnn_model, cnn_prep, cnn_features, cnn_classes, cnn_seq_len = (
        load_deep_model(
            CNN_MODEL_FILE,
            CNN_PREPROCESS_FILE,
            "CNN",
        )
    )
    cnn_results, cnn_count = predict_deep_model(
        features, cnn_model, cnn_prep, cnn_features,
        cnn_classes, cnn_seq_len, "CNN",
    )
    final = final.drop(
        columns=["cnn_prediction", "cnn_confidence"]
    ).merge(cnn_results, on="_original_row_id", how="left")
    print(f"1D-CNN sequences evaluated: {cnn_count:,}")

    # Model output status. Predictions are intentionally absent for points
    # that do not meet the model's training-time input conditions.
    final["model_input_status"] = "Not evaluated"
    final.loc[rf_eligible, "model_input_status"] = "Eligible for point-level RF"
    final.loc[
        features["recording_gap_flag"].fillna(False),
        "model_input_status"
    ] = "Recording gap - no speed prediction"
    final.loc[
        features["speed_kmh"].gt(REVIEW_SPEED_KMH),
        "model_input_status"
    ] = "Review speed (>120 km/h) - excluded from movement models"
    final.loc[
        features["invalid_time_difference_flag"].fillna(False),
        "model_input_status"
    ] = "Invalid time difference"
    final.loc[
        features["time_delta_sec"].isna(),
        "model_input_status"
    ] = "First point or missing time difference"

    predictions_file = (
        PRIVATE_OUTPUT_DIR / "private_gps_model_predictions.csv"
    )
    final.to_csv(predictions_file, index=False)

    # Prediction distribution and confidence summaries.
    summary_rows = []
    model_columns = [
        ("Random_Forest", "random_forest_prediction", "random_forest_confidence"),
        ("LSTM", "lstm_prediction", "lstm_confidence"),
        ("1D_CNN", "cnn_prediction", "cnn_confidence"),
    ]

    for model_name, pred_col, conf_col in model_columns:
        available = final[pred_col].dropna()
        total = len(available)

        if total == 0:
            summary_rows.append({
                "model": model_name,
                "predicted_observations": 0,
                "class": "No predictions",
                "count": 0,
                "percentage": np.nan,
                "mean_confidence": np.nan,
            })
            continue

        confidence_mean = final.loc[
            final[pred_col].notna(), conf_col
        ].mean()

        counts = available.value_counts()
        for class_name in CLASS_NAMES:
            count = int(counts.get(class_name, 0))
            summary_rows.append({
                "model": model_name,
                "predicted_observations": total,
                "class": class_name,
                "count": count,
                "percentage": round(count / total * 100, 3),
                "mean_confidence": round(float(confidence_mean), 4)
                if pd.notna(confidence_mean) else np.nan,
            })

    summary = pd.DataFrame(summary_rows)
    summary_file = (
        PRIVATE_OUTPUT_DIR / "private_model_prediction_summary.csv"
    )
    summary.to_csv(summary_file, index=False)

    # Compact run-quality report.
    quality = pd.DataFrame([{
        "source_observations": len(source_df),
        "valid_feature_observations": len(features),
        "recordings": features["recording_id"].nunique(),
        "segments": features[["recording_id", "segment_id"]].drop_duplicates().shape[0],
        "recording_gaps_over_300s": int(features["recording_gap_flag"].sum()),
        "gps_jump_flags_over_160kmh": int(features["gps_jump_flag"].sum()),
        "invalid_time_differences": int(
            features["invalid_time_difference_flag"].sum()
        ),
        "speed_over_120kmh_excluded": int(
            features["speed_kmh"].gt(REVIEW_SPEED_KMH).sum()
        ),
        "rf_points_predicted": int(final["random_forest_prediction"].notna().sum()),
        "lstm_points_predicted": int(final["lstm_prediction"].notna().sum()),
        "cnn_points_predicted": int(final["cnn_prediction"].notna().sum()),
        "lstm_sequences": lstm_count,
        "cnn_sequences": cnn_count,
    }])
    quality_file = PRIVATE_OUTPUT_DIR / "private_model_evaluation_quality_report.csv"
    quality.to_csv(quality_file, index=False)

    print("\n" + "=" * 65)
    print("PRIVATE MODEL EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Prediction file: {predictions_file}")
    print(f"Prediction summary: {summary_file}")
    print(f"Quality report: {quality_file}")
    print(f"Engineered features: {feature_output}")
    print("\nIMPORTANT:")
    print("- These are model predictions, not verified ground-truth accuracy.")
    print("- Private journeys were not used to train or fit preprocessing.")
    print("- Predictions are withheld for invalid gaps and speeds above 120 km/h.")
    print("- LSTM/CNN predictions are attached to each sequence's final observation.")


if __name__ == "__main__":
    main()
'''
path = Path("/mnt/data/evaluate_private_gps.py")
path.write_text(script, encoding="utf-8")
print(f"Created: {path}")
