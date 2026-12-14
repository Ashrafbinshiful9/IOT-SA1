
from pathlib import Path
import os
import random

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

DATA_FILE = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_movement_labels.csv"
)

OUTPUT_DIR = DATA_FILE.parent

LABEL_COLUMN = "movement_state"
GROUP_COLUMNS = ["user_id", "track_id", "interval_id"]

FEATURE_COLUMNS = [
    "elevation_m",
    "time_delta_sec",
    "distance_m",
    "speed_kmh",
    "acceleration_mps2",
    "bearing_deg",
    "elevation_change_m",
    "rolling_speed_kmh"
]

CLASS_NAMES = [
    "Stationary",
    "Slow_Traffic",
    "Cruising"
]

LABEL_TO_ID = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

SEQUENCE_LENGTH = 20
SEQUENCE_STRIDE = 5

HIDDEN_SIZE = 32
EPOCHS = 6
BATCH_SIZE = 256
LEARNING_RATE = 0.001

RANDOM_SEED = 42

# CPU training
DEVICE = torch.device("cpu")
torch.set_num_threads(
    max(1, min(8, os.cpu_count() or 1))
)

# =========================================================
# 2. REPRODUCIBILITY
# =========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =========================================================
# 3. LOAD DATA
# =========================================================

print("\nLSTM MOVEMENT CLASSIFICATION")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

required_columns = (
    GROUP_COLUMNS
    + FEATURE_COLUMNS
    + [LABEL_COLUMN, "timestamp"]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
    utc=True
)

df["time_delta_sec"] = pd.to_numeric(
    df["time_delta_sec"],
    errors="coerce"
)

df = df.dropna(
    subset=GROUP_COLUMNS + ["timestamp"]
).copy()

# Keep only the three intended classes.
# Other labels break sequence continuity.

df = df.sort_values(
    GROUP_COLUMNS + ["timestamp"]
).reset_index(drop=True)

print("Eligible observations:", len(df))
print("Users:", df["user_id"].nunique())
print("Sequence length:", SEQUENCE_LENGTH)
print("Sequence stride:", SEQUENCE_STRIDE)
print("Training device:", DEVICE)

# =========================================================
# 4. PREPARE NUMERICAL FEATURES
# =========================================================


# =========================================================
# 4. PREPARE NUMERICAL FEATURES
# =========================================================

for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df[FEATURE_COLUMNS] = df[
    FEATURE_COLUMNS
].replace(
    [np.inf, -np.inf], np.nan
)

feature_array = df[
    FEATURE_COLUMNS
].to_numpy(dtype=np.float32)

label_array = (
    df[LABEL_COLUMN]
    .map(LABEL_TO_ID)
    .fillna(-1)
    .to_numpy(dtype=np.int64)
)


# =========================================================
# 5. BUILD SEQUENCES
# =========================================================

print("\nBuilding GPS sequences...")
print("This may take a little time.")

all_sequences = []
all_targets = []
all_users = []

grouped = df.groupby(
    GROUP_COLUMNS,
    sort=False,
    dropna=False
).indices

for group_number, row_indices in enumerate(
    grouped.values(),
    start=1
):

    row_indices = np.asarray(
        row_indices,
        dtype=np.int64
    )

    # The dataframe is already sorted by group and timestamp.
    segment = []

    user_id = df.iloc[row_indices[0]]["user_id"]

    def save_segment(indices):

        if len(indices) < SEQUENCE_LENGTH:
            return

        last_start = len(indices) - SEQUENCE_LENGTH

        for start in range(
            0,
            last_start + 1,
            SEQUENCE_STRIDE
        ):

            window_indices = indices[
                start:start + SEQUENCE_LENGTH
            ]

            sequence = feature_array[
                window_indices
            ]

            target = label_array[
                window_indices[-1]
            ]

            all_sequences.append(sequence)
            all_targets.append(target)
            all_users.append(user_id)

    for row_index in row_indices:
            
        current_label = label_array[row_index]

        # Break sequences at Uncertain and Review observations.
        if current_label < 0:
            save_segment(segment)
            segment = []
            continue

        dt = df.iloc[row_index]["time_delta_sec"]

        # A non-valid label or an invalid/long time gap
        # must not connect two sequence segments.
        if segment and (
            pd.isna(dt)
            or dt <= 0
            or dt > 300
        ):
            save_segment(segment)
            segment = []

        segment.append(row_index)

    save_segment(segment)

    if group_number % 500 == 0:
        print(
            f"Processed {group_number:,} trajectory groups..."
        )

if not all_sequences:
    raise ValueError(
        "No sequences were created. "
        "Check trajectory lengths and time gaps."
    )

X = np.asarray(
    all_sequences,
    dtype=np.float32
)

y = np.asarray(
    all_targets,
    dtype=np.int64
)

groups = np.asarray(all_users)

print("\nSequence creation completed.")
print("Total sequences:", len(X))
print("Sequence shape:", X.shape)
print("Users with sequences:", len(np.unique(groups)))

print("\nSequence class distribution:")

for class_id, class_name in enumerate(CLASS_NAMES):
    count = np.sum(y == class_id)
    print(
        f"{class_name}: {count:,} "
        f"({count / len(y) * 100:.2f}%)"
    )

# =========================================================
# 6. LSTM MODEL
# =========================================================

class MovementLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        number_of_classes
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Linear(
            hidden_size,
            number_of_classes
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        # Use the final time step.
        final_output = output[:, -1, :]

        return self.classifier(final_output)


# =========================================================
# 7. PREPROCESSING
# =========================================================

def fit_preprocessing(X_train):

    number_of_features = X_train.shape[2]

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = StandardScaler()

    flattened = X_train.reshape(
        -1,
        number_of_features
    )

    imputed = imputer.fit_transform(flattened)

    scaler.fit(imputed)

    return imputer, scaler


def transform_sequences(X_data, imputer, scaler):

    number_of_features = X_data.shape[2]

    flattened = X_data.reshape(
        -1,
        number_of_features
    )

    imputed = imputer.transform(flattened)

    scaled = scaler.transform(imputed)

    return scaled.reshape(
        X_data.shape
    ).astype(np.float32)


# =========================================================
# 8. TRAINING FUNCTION
# =========================================================

def train_model(X_train, y_train):

    model = MovementLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=HIDDEN_SIZE,
        number_of_classes=len(CLASS_NAMES)
    ).to(DEVICE)

    class_counts = np.bincount(
        y_train,
        minlength=len(CLASS_NAMES)
    )

    class_weights = np.zeros(
        len(CLASS_NAMES),
        dtype=np.float32
    )

    present = class_counts > 0

    class_weights[present] = (
        len(y_train)
        / (
            len(CLASS_NAMES)
            * class_counts[present]
        )
    )

    weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(
                outputs,
                batch_y
            )

            loss.backward()

            optimizer.step()

            batch_size = len(batch_y)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / max(
            total_samples, 1
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    return model


# =========================================================
# 9. PREDICTION FUNCTION
# =========================================================

def predict_model(model, X_test):

    model.eval()

    predictions = []

    dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    with torch.no_grad():

        for (batch_X,) in loader:

            outputs = model(batch_X.to(DEVICE))

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy().tolist()
            )

    return np.asarray(
        predictions,
        dtype=np.int64
    )


# =========================================================
# 10. LEAVE-ONE-USER-OUT EVALUATION
# =========================================================

print("\n" + "=" * 60)
print("LEAVE-ONE-USER-OUT EVALUATION")
print("=" * 60)

logo = LeaveOneGroupOut()

all_actual = []
all_predicted = []
fold_results = []

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    held_out_user = groups[test_idx][0]

    print("\n" + "-" * 60)
    print(f"FOLD {fold}")
    print("Held-out user:", held_out_user)
    print("Training sequences:", len(train_idx))
    print("Testing sequences:", len(test_idx))

    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Fit preprocessing only on training data.
    imputer, scaler = fit_preprocessing(
        X_train_raw
    )

    X_train = transform_sequences(
        X_train_raw,
        imputer,
        scaler
    )

    X_test = transform_sequences(
        X_test_raw,
        imputer,
        scaler
    )

    model = train_model(
        X_train,
        y_train
    )

    predictions = predict_model(
        model,
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    all_actual.extend(y_test.tolist())
    all_predicted.extend(predictions.tolist())

    fold_results.append({
        "held_out_user": held_out_user,
        "training_sequences": len(train_idx),
        "testing_sequences": len(test_idx),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

# =========================================================
# 11. OVERALL EVALUATION
# =========================================================

print("\n" + "=" * 60)
print("OVERALL LSTM RESULTS")
print("=" * 60)

overall_accuracy = accuracy_score(
    all_actual,
    all_predicted
)

overall_macro_f1 = f1_score(
    all_actual,
    all_predicted,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_macro_f1:.4f}")

print("\nOverall classification report:")

print(
    classification_report(
        all_actual,
        all_predicted,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

cm = confusion_matrix(
    all_actual,
    all_predicted,
    labels=[0, 1, 2]
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

print("\nConfusion matrix:")
print(cm_df)

# =========================================================
# 12. SAVE EVALUATION RESULTS
# =========================================================

pd.DataFrame(fold_results).to_csv(
    OUTPUT_DIR / "lstm_user_results.csv",
    index=False
)

cm_df.to_csv(
    OUTPUT_DIR / "lstm_confusion_matrix.csv"
)

pd.DataFrame({
    "actual": all_actual,
    "predicted": all_predicted
}).to_csv(
    OUTPUT_DIR / "lstm_predictions.csv",
    index=False
)

# =========================================================
# 13. TRAIN FINAL MODEL ON ALL SEQUENCES
# =========================================================

print("\nTraining final LSTM on all available sequences...")

final_imputer, final_scaler = fit_preprocessing(X)

X_all_scaled = transform_sequences(
    X,
    final_imputer,
    final_scaler
)

final_model = train_model(
    X_all_scaled,
    y
)

torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "input_size": len(FEATURE_COLUMNS),
        "hidden_size": HIDDEN_SIZE,
        "number_of_classes": len(CLASS_NAMES),
        "sequence_length": SEQUENCE_LENGTH,
        "class_names": CLASS_NAMES,
        "feature_columns": FEATURE_COLUMNS
    },
    OUTPUT_DIR / "lstm_movement_model.pt"
)

joblib.dump(
    {
        "imputer": final_imputer,
        "scaler": final_scaler,
        "feature_columns": FEATURE_COLUMNS,
        "class_names": CLASS_NAMES,
        "sequence_length": SEQUENCE_LENGTH
    },
    OUTPUT_DIR / "lstm_preprocessing.pkl"
)

# =========================================================
# 14. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("LSTM EXPERIMENT COMPLETED")
print("=" * 60)

print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_macro_f1:.4f}")

print("\nSaved files:")
print("- lstm_movement_model.pt")
print("- lstm_preprocessing.pkl")
print("- lstm_user_results.csv")
print("- lstm_confusion_matrix.csv")
print("- lstm_predictions.csv")

print("\nOutput folder:", OUTPUT_DIR)
