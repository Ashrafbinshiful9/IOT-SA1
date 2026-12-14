
import pandas as pd
from pathlib import Path

file_path = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_driving_features.csv"
)

df = pd.read_csv(file_path)

speed = df["speed_kmh"].dropna()

print("\nMOVEMENT SPEED REPORT")
print("---------------------")

ranges = [
    ("0 km/h", speed == 0),
    ("Above 0 to 3 km/h", (speed > 0) & (speed <= 3)),
    ("Above 3 to 10 km/h", (speed > 3) & (speed <= 10)),
    ("Above 10 to 30 km/h", (speed > 10) & (speed <= 30)),
    ("Above 30 to 60 km/h", (speed > 30) & (speed <= 60)),
    ("Above 60 to 120 km/h", (speed > 60) & (speed <= 120)),
    ("Above 120 km/h", speed > 120),
]

for label, condition in ranges:
    count = condition.sum()
    percentage = count / len(speed) * 100

    print(
        f"{label:25} : "
        f"{count:8} ({percentage:.2f}%)"
    )

print("\nMissing speed observations:", df["speed_kmh"].isna().sum())
