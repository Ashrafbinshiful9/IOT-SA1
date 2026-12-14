
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ==================================================
# 1. FILE PATHS
# ==================================================

DATA_FILE = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_movement_labels.csv"
)

OUTPUT_DIR = DATA_FILE.parent

# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(DATA_FILE)

print("\nRANDOM FOREST TRAINING")
print("=" * 55)

print("Total observations:", len(df))

LABEL_COLUMN = "movement_state"
GROUP_COLUMN = "user_id"

required_columns = [LABEL_COLUMN, GROUP_COLUMN]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Keep only the three intended movement classes
valid_classes = [
    "Stationary",
    "Slow_Traffic",
    "Cruising"
]

df = df[df[LABEL_COLUMN].isin(valid_classes)].copy()

print("Observations used:", len(df))
print("\nClass distribution:")
print(df[LABEL_COLUMN].value_counts())

# ==================================================
# 3. SELECT FEATURES
# ==================================================

# Use engineered numerical features.
# Exclude identifiers, raw coordinates, timestamps,
# labels and quality flags.

excluded_columns = {
    LABEL_COLUMN,
    "driving_label",
    "driving_mode_original",
    "user_id",
    "track_id",
    "interval_id",
    "latitude",
    "longitude",
    "timestamp",
    "date",
    "time",
    "excel_date",
    "unused",
    "altitude_feet",
    "recording_gap_flag",
    "gps_jump_flag",
    "long_gap_flag",
    "first_point_flag",
    "potential_stop",
    "previous_state"
}

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_columns = [
    col for col in numeric_columns
    if col not in excluded_columns
]

if not feature_columns:
    raise ValueError(
        "No numerical features found. "
        "Check the input CSV columns."
    )

X = df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

y = df[LABEL_COLUMN]
groups = df[GROUP_COLUMN]

print("\nFeatures selected:")
for feature in feature_columns:
    print("-", feature)

print("\nNumber of features:", len(feature_columns))

# ==================================================
# 4. RANDOM FOREST MODEL
# ==================================================

def create_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

# ==================================================
# 5. LEAVE-ONE-USER-OUT EVALUATION
# ==================================================

logo = LeaveOneGroupOut()

all_actual = []
all_predicted = []

fold_results = []

for fold, (train_index, test_index) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    held_out_user = groups.iloc[test_index].iloc[0]

    print("\n" + "-" * 55)
    print(f"FOLD {fold}")
    print("Held-out user:", held_out_user)
    print("Training observations:", len(X_train))
    print("Testing observations:", len(X_test))

    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=valid_classes,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=valid_classes,
            zero_division=0
        )
    )

    all_actual.extend(y_test.tolist())
    all_predicted.extend(predictions.tolist())

    fold_results.append({
        "held_out_user": held_out_user,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

# ==================================================
# 6. OVERALL EVALUATION
# ==================================================

print("\n" + "=" * 55)
print("OVERALL LEAVE-ONE-USER-OUT RESULTS")
print("=" * 55)

overall_accuracy = accuracy_score(
    all_actual,
    all_predicted
)

overall_macro_f1 = f1_score(
    all_actual,
    all_predicted,
    labels=valid_classes,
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
        labels=valid_classes,
        zero_division=0
    )
)

cm = confusion_matrix(
    all_actual,
    all_predicted,
    labels=valid_classes
)

cm_df = pd.DataFrame(
    cm,
    index=valid_classes,
    columns=valid_classes
)

print("\nConfusion matrix:")
print(cm_df)

# ==================================================
# 7. SAVE EVALUATION RESULTS
# ==================================================

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    OUTPUT_DIR / "random_forest_user_results.csv",
    index=False
)

cm_df.to_csv(
    OUTPUT_DIR / "random_forest_confusion_matrix.csv"
)

predictions_df = pd.DataFrame({
    "actual": all_actual,
    "predicted": all_predicted
})

predictions_df.to_csv(
    OUTPUT_DIR / "random_forest_predictions.csv",
    index=False
)

# ==================================================
# 8. TRAIN FINAL MODEL ON ALL PUBLIC DATA
# ==================================================

print("\nTraining final Random Forest on all eligible data...")

final_model = create_model()

final_model.fit(X, y)

joblib.dump(
    {
        "model": final_model,
        "features": feature_columns,
        "classes": valid_classes
    },
    OUTPUT_DIR / "random_forest_model.pkl"
)

# Save feature importance
classifier = final_model.named_steps["classifier"]

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": classifier.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nFeature importance:")
print(importance_df.to_string(index=False))

# ==================================================
# 9. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("RANDOM FOREST EXPERIMENT COMPLETED")
print("=" * 55)

print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall macro F1: {overall_macro_f1:.4f}")

print("\nFiles saved:")
print("- random_forest_model.pkl")
print("- random_forest_user_results.csv")
print("- random_forest_confusion_matrix.csv")
print("- random_forest_predictions.csv")
print("- random_forest_feature_importance.csv")

print("\nOutput directory:", OUTPUT_DIR)
