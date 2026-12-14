
import pandas as pd
from pathlib import Path

file_path = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_driving_features.csv"
)

df = pd.read_csv(file_path)

speed = df["speed_kmh"].dropna()

print("\nGPS SPEED QUALITY REPORT")
print("------------------------")

print("Total observations:", len(df))
print("Valid speed observations:", len(speed))

thresholds = [120, 160, 200, 300, 500, 1000]

print("\nOBSERVATIONS ABOVE SPEED THRESHOLDS")
print("----------------------------------")

for threshold in thresholds:
    count = (speed > threshold).sum()
    percentage = count / len(speed) * 100

    print(
        f"Above {threshold:4} km/h: "
        f"{count:6} observations ({percentage:.4f}%)"
    )

print("\nSPEED DISTRIBUTION")
print("------------------")

print(speed.describe(percentiles=[
    0.50, 0.90, 0.95, 0.99, 0.999
]))
