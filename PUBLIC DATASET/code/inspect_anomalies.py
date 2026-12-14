import pandas as pd

FILE_PATH = (
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1"
    r"\output\gps_cleaned_features.csv"
)

df = pd.read_csv(FILE_PATH)

columns = [
    "track_id",
    "timestamp",
    "latitude",
    "longitude",
    "time_delta_sec",
    "distance_km",
    "speed_kmh",
    "high_speed_flag",
    "long_gap_flag",
]

print("\n========== HIGH-SPEED OBSERVATIONS ==========")
high_speed = df[df["high_speed_flag"] == True]
print(high_speed[columns].to_string(index=False))

print("\n========== LONG RECORDING GAPS ==========")
long_gaps = df[df["long_gap_flag"] == True]
print(long_gaps[columns].to_string(index=False))

print("\n========== INSPECTION COUNTS ==========")
print("High-speed observations:", len(high_speed))
print("Long recording gaps:", len(long_gaps))