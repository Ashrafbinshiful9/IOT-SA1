
from pathlib import Path
import random
import pickle
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"C:\Users\ASUS TUF F16\Desktop\ephin sa1")
INPUT_FILE = BASE_DIR / "output" / "geolife_movement_labels.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COLUMNS = ["user_id", "track_id", "interval_id"]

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
LABEL_TO_ID = {
    "Stationary": 0,
    "Slow_Traffic": 1,
    "Cruising": 2,
}

SEQUENCE_LENGTH = 20
SEQUENCE_STRIDE = 5
MAX_GAP_SECONDS = 300

EPOCHS = 6
BATCH_SIZE = 256
LEARNING_RATE = 0.001

RANDOM_SEED = 42
DEVICE = torch.device("cpu")

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

print("=" * 60)
print("1D-CNN MOVEMENT CLASSIFICATION")
print("=" * 60)

print(f"Training device: {DEVICE}")

# ============================================================
# 3. LOAD AND PREPARE DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = (
    GROUP_COLUMNS
    + FEATURE_COLUMNS
    + ["movement_state", "timestamp"]
)

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce", utc=True
)

df = df.dropna(
    subset=GROUP_COLUMNS + ["timestamp", "movement_state"]
).copy()

# Keep all rows initially. Uncertain and Review rows will
# break sequences rather than being removed before grouping.
df["label_id"] = (
    df["movement_state"]
    .map(LABEL_TO_ID)
    .fillna(-1)
    .astype(int)
)

for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(
    GROUP_COLUMNS + ["timestamp"]
).reset_index(drop=True)

print(f"Eligible observations: {len(df)}")
print(f"Users: {df['user_id'].nunique()}")
print(f"Sequence length: {SEQUENCE_LENGTH}")
print(f"Sequence stride: {SEQUENCE_STRIDE}")

# ============================================================
# 4. BUILD SEQUENCES
# ============================================================

def create_sequences(dataframe):
    sequences = []
    labels = []
    sequence_users = []

    processed_groups = 0

    for group_key, group in dataframe.groupby(
        GROUP_COLUMNS, sort=False
    ):
        group = group.reset_index(drop=True)

        feature_array = group[FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )

        label_array = group["label_id"].to_numpy(
            dtype=np.int64
        )

        time_deltas = group["time_delta_sec"].to_numpy(
            dtype=np.float64
        )

        segment = []

        def save_segment(indices):
            if len(indices) < SEQUENCE_LENGTH:
                return

            for start in range(
                0,
                len(indices) - SEQUENCE_LENGTH + 1,
                SEQUENCE_STRIDE,
            ):
                window_indices = indices[
                    start:start + SEQUENCE_LENGTH
                ]

                window = feature_array[window_indices]
                target = label_array[window_indices[-1]]

                sequences.append(window)
                labels.append(target)
                sequence_users.append(str(group_key[0]))

        for row_index in range(len(group)):
            current_label = label_array[row_index]
            current_delta = time_deltas[row_index]

            # Uncertain and Review observations break a sequence.
            if current_label < 0:
                save_segment(segment)
                segment = []
                continue

            # Break at invalid or long time gaps.
            if segment:
                if (
                    not np.isfinite(current_delta)
                    or current_delta <= 0
                    or current_delta > MAX_GAP_SECONDS
                ):
                    save_segment(segment)
                    segment = []

            segment.append(row_index)

        save_segment(segment)

        processed_groups += 1

        if processed_groups % 500 == 0:
            print(
                f"Processed {processed_groups} trajectory groups..."
            )

    if not sequences:
        raise ValueError(
            "No sequences were created. Check the input data "
            "and sequence settings."
        )

    X = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    users = np.asarray(sequence_users)

    return X, y, users


print("\nBuilding GPS sequences...")
print("This may take a little time.")

X, y, sequence_users = create_sequences(df)

print("\nSequence creation completed.")
print(f"Total sequences: {len(X)}")
print(f"Sequence shape: {X.shape}")
print(
    f"Users with sequences: {len(np.unique(sequence_users))}"
)

print("\nSequence class distribution:")

for class_id, class_name in enumerate(CLASS_NAMES):
    count = int(np.sum(y == class_id))
    percentage = count / len(y) * 100

    print(
        f"{class_name}: {count:,} ({percentage:.2f}%)"
    )

# ============================================================
# 5. DEFINE THE 1D-CNN MODEL
# ============================================================

class CNN1D(nn.Module):

    def __init__(self, number_of_features, number_of_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(
                in_channels=number_of_features,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            nn.Dropout(0.3),
            nn.Linear(64, number_of_classes),
        )

    def forward(self, x):
        # Input: batch, sequence length, features
        # Conv1D expects: batch, features, sequence length
        x = x.transpose(1, 2)
        return self.network(x)


# ============================================================
# 6. TRAINING FUNCTION
# ============================================================

def train_model(model, X_train, y_train, epochs=EPOCHS):

    counts = np.bincount(
        y_train, minlength=len(CLASS_NAMES)
    )

    class_weights = len(y_train) / (
        len(CLASS_NAMES) * np.maximum(counts, 1)
    )

    weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    model.to(DEVICE)

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            batch_size = len(batch_y)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    return model


# ============================================================
# 7. LEAVE-ONE-USER-OUT EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("LEAVE-ONE-USER-OUT EVALUATION")
print("=" * 60)

all_predictions = []
all_true_labels = []
fold_results = []

unique_users = np.unique(sequence_users)

for fold_number, held_out_user in enumerate(
    unique_users, start=1
):

    print("\n" + "-" * 60)
    print(f"FOLD {fold_number}")
    print(f"Held-out user: {held_out_user}")

    train_mask = sequence_users != held_out_user
    test_mask = sequence_users == held_out_user

    X_train_raw = X[train_mask]
    X_test_raw = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    print(f"Training sequences: {len(X_train_raw)}")
    print(f"Testing sequences: {len(X_test_raw)}")

    if len(X_train_raw) == 0 or len(X_test_raw) == 0:
        print("Skipping fold because training or test data is empty.")
        continue

    # Fit preprocessing ONLY on training observations.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_flat = X_train_raw.reshape(
        -1, len(FEATURE_COLUMNS)
    )

    test_flat = X_test_raw.reshape(
        -1, len(FEATURE_COLUMNS)
    )

    train_flat = imputer.fit_transform(train_flat)
    test_flat = imputer.transform(test_flat)

    train_flat = scaler.fit_transform(train_flat)
    test_flat = scaler.transform(test_flat)

    X_train = train_flat.reshape(
        -1, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)
    ).astype(np.float32)

    X_test = test_flat.reshape(
        -1, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)
    ).astype(np.float32)

    model = CNN1D(
        number_of_features=len(FEATURE_COLUMNS),
        number_of_classes=len(CLASS_NAMES),
    )

    model = train_model(model, X_train, y_train)

    model.eval()

    test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(test_tensor)
        predictions = torch.argmax(
            outputs, dim=1
        ).cpu().numpy()

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    fold_results.append({
        "held_out_user": held_out_user,
        "training_sequences": len(X_train),
        "testing_sequences": len(X_test),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    })

    all_predictions.extend(predictions.tolist())
    all_true_labels.extend(y_test.tolist())


# ============================================================
# 8. OVERALL RESULTS
# ============================================================

all_predictions = np.asarray(all_predictions)
all_true_labels = np.asarray(all_true_labels)

overall_accuracy = accuracy_score(
    all_true_labels, all_predictions
)

overall_macro_f1 = f1_score(
    all_true_labels,
    all_predictions,
    average="macro",
    labels=list(range(len(CLASS_NAMES))),
    zero_division=0,
)

overall_cm = confusion_matrix(
    all_true_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
)

print("\n" + "=" * 60)
print("OVERALL 1D-CNN RESULTS")
print("=" * 60)

print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_macro_f1:.4f}")

print("\nOverall classification report:")
print(
    classification_report(
        all_true_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

print("\nConfusion matrix:")
print(
    pd.DataFrame(
        overall_cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )
)

# Save fold results.
pd.DataFrame(fold_results).to_csv(
    OUTPUT_DIR / "cnn_1d_user_results.csv",
    index=False,
)

# Save confusion matrix.
pd.DataFrame(
    overall_cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(
    OUTPUT_DIR / "cnn_1d_confusion_matrix.csv"
)

# Save predictions.
pd.DataFrame({
    "actual": [
        CLASS_NAMES[value] for value in all_true_labels
    ],
    "predicted": [
        CLASS_NAMES[value] for value in all_predictions
    ],
}).to_csv(
    OUTPUT_DIR / "cnn_1d_predictions.csv",
    index=False,
)

# ============================================================
# 9. TRAIN FINAL MODEL ON ALL SEQUENCES
# ============================================================

print("\nTraining final 1D-CNN on all available sequences...")

final_imputer = SimpleImputer(strategy="median")
final_scaler = StandardScaler()

all_flat = X.reshape(
    -1, len(FEATURE_COLUMNS)
)

all_flat = final_imputer.fit_transform(all_flat)
all_flat = final_scaler.fit_transform(all_flat)

X_all = all_flat.reshape(
    -1, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)
).astype(np.float32)

final_model = CNN1D(
    number_of_features=len(FEATURE_COLUMNS),
    number_of_classes=len(CLASS_NAMES),
)

final_model = train_model(
    final_model,
    X_all,
    y,
)

# Save final model weights and experiment metadata.
torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "feature_columns": FEATURE_COLUMNS,
        "class_names": CLASS_NAMES,
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_stride": SEQUENCE_STRIDE,
    },
    OUTPUT_DIR / "cnn_1d_movement_model.pt",
)

with open(
    OUTPUT_DIR / "cnn_1d_preprocessing.pkl",
    "wb",
) as file:
    pickle.dump(
        {
            "imputer": final_imputer,
            "scaler": final_scaler,
            "feature_columns": FEATURE_COLUMNS,
            "class_names": CLASS_NAMES,
        },
        file,
    )

print("\n" + "=" * 60)
print("1D-CNN EXPERIMENT COMPLETED")
print("=" * 60)

print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_macro_f1:.4f}")

print("\nSaved files:")
print("- cnn_1d_movement_model.pt")
print("- cnn_1d_preprocessing.pkl")
print("- cnn_1d_user_results.csv")
print("- cnn_1d_confusion_matrix.csv")
print("- cnn_1d_predictions.csv")

print(f"\nOutput folder: {OUTPUT_DIR}")
