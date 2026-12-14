
import pandas as pd
from pathlib import Path

file_path = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\output\geolife_driving_features.csv"
)

df = pd.read_csv(file_path)

# Show the 20 highest calculated speeds
top_speeds = df.nlargest(20, "speed_kmh")

columns = [
    "user_id",
    "track_id",
    "interval_id",
    "timestamp",
    "latitude",
    "longitude",
    "time_delta_sec",
    "distance_m",
    "speed_kmh",
    "driving_mode_original"
]

print("\nTOP 20 HIGHEST GPS SPEEDS")
print("-------------------------")

print(
    top_speeds[columns].to_string(index=False)
)
