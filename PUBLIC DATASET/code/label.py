
from pathlib import Path
import pandas as pd

DATA_ROOT = Path(
    r"C:\Users\ASUS TUF F16\Downloads\Geolife Trajectories 1.3\Geolife Trajectories 1.3\Data"
)

all_labels = []

for user_folder in sorted(DATA_ROOT.iterdir()):

    if not user_folder.is_dir():
        continue

    labels_file = user_folder / "labels.txt"

    if not labels_file.exists():
        continue

    try:
        df = pd.read_csv(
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

        df["user_id"] = user_folder.name
        df["transport_mode"] = (
            df["transport_mode"].astype(str).str.lower()
        )

        all_labels.append(df)

    except Exception as error:
        print(f"Could not read {user_folder.name}: {error}")

if not all_labels:
    print("No transportation labels found.")
    raise SystemExit

labels = pd.concat(all_labels, ignore_index=True)

print("\nTRANSPORTATION MODE SUMMARY")
print("---------------------------")

print(labels["transport_mode"].value_counts())

driving = labels[
    labels["transport_mode"].isin(["car", "taxi"])
]

print("\nDRIVING SUMMARY")
print("---------------")

print("Total driving intervals:", len(driving))
print("Users with driving labels:", driving["user_id"].nunique())

print("\nDRIVING INTERVALS BY USER")
print("-------------------------")

print(
    driving.groupby(["user_id", "transport_mode"])
    .size()
    .unstack(fill_value=0)
)

# Save results
labels.to_csv("all_transport_labels.csv", index=False)
driving.to_csv("geolife_driving_labels.csv", index=False)

print("\nSaved:")
print("all_transport_labels.csv")
print("geolife_driving_labels.csv")
