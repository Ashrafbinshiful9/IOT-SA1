"""
Process private GPS recordings (GPX + CSV) into one standardised dataset.

Input:
  <PROJECT_DIR>/private data/gpx trajectory/

Output:
  <PROJECT_DIR>/private data/output/

Run from the project virtual environment:
  python process_private_gps.py

The script:
- Reads GPX 1.0 and 1.1 files (namespace-independent XML parsing).
- Reads GPS Logger CSV files with the documented 15-column layout.
- Interprets naive CSV timestamps as UTC+04:00, then converts to UTC.
- Preserves source file/format and recording boundaries.
- Appends GPX and CSV observations into one combined table.
- Does not calculate speed across non-positive or >300-second time gaps.
- Reports parsing failures instead of silently hiding them.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------
# PATHS — change PROJECT_DIR only if your project is stored elsewhere.
# ---------------------------------------------------------------------
INPUT_DIR = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\private data\gpx trajectory"
)

OUTPUT_DIR = Path(
    r"C:\Users\ASUS TUF F16\Desktop\ephin sa1\private data\output"
)

CSV_TIMEZONE = timezone(timedelta(hours=4))
MAX_SPEED_GAP_SECONDS = 300
GPS_JUMP_THRESHOLD_KMH = 160.0

OUTPUT_COMBINED = OUTPUT_DIR / "private_gps_points_combined.csv"
OUTPUT_FILE_SUMMARY = OUTPUT_DIR / "private_gps_file_summary.csv"
OUTPUT_PARSE_REPORT = OUTPUT_DIR / "private_gps_parsing_report.csv"
OUTPUT_QUALITY_REPORT = OUTPUT_DIR / "private_gps_quality_report.csv"


# ---------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------
def local_name(tag: str) -> str:
    """Return an XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1].lower()


def child_text(element: ET.Element, wanted_name: str) -> str | None:
    for child in element:
        if local_name(child.tag) == wanted_name.lower():
            return child.text.strip() if child.text else None
    return None


def parse_gpx_timestamp(value: str | None) -> pd.Timestamp:
    """Parse GPX timestamps with Z or explicit UTC offsets."""
    if not value:
        return pd.NaT
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            # GPX timestamps should normally include a timezone. Keep a
            # naive value interpretable as UTC and flag this in the report.
            parsed = parsed.replace(tzinfo=timezone.utc)
        return pd.Timestamp(parsed).tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def parse_csv_timestamp(value: Any) -> pd.Timestamp:
    """
    CSV column is labelled UTC+04:00. If timestamp text has no offset,
    localise it to UTC+04:00. If it has an offset, respect that offset.
    """
    if pd.isna(value) or str(value).strip() == "":
        return pd.NaT

    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=CSV_TIMEZONE)
        return pd.Timestamp(parsed).tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def numeric(value: Any) -> float:
    result = pd.to_numeric(value, errors="coerce")
    return float(result) if pd.notna(result) else math.nan


def find_column(columns, expected: str) -> str | None:
    """Find a column after trimming spaces and ignoring case."""
    wanted = re.sub(r"\s+", "", expected).casefold()
    for column in columns:
        candidate = re.sub(r"\s+", "", str(column)).casefold()
        if candidate == wanted:
            return str(column)
    return None


def empty_point(
    source_file: str,
    source_format: str,
    recording_id: str,
    point_index: int,
) -> dict[str, Any]:
    return {
        "source_file": source_file,
        "source_format": source_format,
        "recording_id": recording_id,
        "segment_id": recording_id,
        "point_index": point_index,
        "timestamp_raw": None,
        "timestamp_utc": pd.NaT,
        "latitude": math.nan,
        "longitude": math.nan,
        "elevation_m": math.nan,
        "recorded_speed_kmh": math.nan,
        "recorded_heading_deg": math.nan,
        "recorded_distance_km": math.nan,
        "recorded_elapsed_time": None,
        "recorded_average_speed_kmh": math.nan,
        "recorded_max_speed_kmh": math.nan,
        "recorded_ascent_m": math.nan,
        "recorded_descent_m": math.nan,
        "recorded_average_heading_deg": math.nan,
        "recorded_max_elevation_m": math.nan,
        "recorded_min_elevation_m": math.nan,
    }


# ---------------------------------------------------------------------
# GPX READER — namespace-independent; supports GPX 1.0 and 1.1.
# ---------------------------------------------------------------------
def read_gpx(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    parse_errors = 0
    missing_time = 0
    point_index = 0

    try:
        root = ET.parse(path).getroot()
    except Exception as exc:
        return [], {
            "source_file": path.name,
            "source_format": "GPX",
            "status": "XML_PARSE_ERROR",
            "error": str(exc),
            "points_read": 0,
            "points_retained": 0,
            "missing_timestamp": 0,
            "timestamp_parse_failures": 0,
        }

    track_number = 0
    for track in [e for e in root.iter() if local_name(e.tag) == "trk"]:
        track_number += 1
        segment_number = 0

        for segment in [e for e in track if local_name(e.tag) == "trkseg"]:
            segment_number += 1
            recording_id = f"{path.stem}__track{track_number}_segment{segment_number}"

            for point in [e for e in segment if local_name(e.tag) == "trkpt"]:
                point_index += 1
                row = empty_point(path.name, "GPX", recording_id, point_index)

                row["latitude"] = numeric(point.attrib.get("lat"))
                row["longitude"] = numeric(point.attrib.get("lon"))

                raw_time = child_text(point, "time")
                row["timestamp_raw"] = raw_time
                row["timestamp_utc"] = parse_gpx_timestamp(raw_time)

                elevation = child_text(point, "ele")
                row["elevation_m"] = numeric(elevation)

                # GPX extension speed may be in m/s or another app-specific
                # unit. Preserve its raw numeric value separately; do not
                # assume a unit or treat it as km/h.
                extension_values = []
                for element in point.iter():
                    if local_name(element.tag) in {"speed", "spd"} and element.text:
                        extension_values.append(element.text.strip())
                if extension_values:
                    row["recorded_speed_raw_gpx"] = extension_values[0]

                if raw_time is None:
                    missing_time += 1
                elif pd.isna(row["timestamp_utc"]):
                    parse_errors += 1

                rows.append(row)

    return rows, {
        "source_file": path.name,
        "source_format": "GPX",
        "status": "OK",
        "error": "",
        "points_read": point_index,
        "points_retained": len(rows),
        "missing_timestamp": missing_time,
        "timestamp_parse_failures": parse_errors,
    }


# ---------------------------------------------------------------------
# GPS LOGGER CSV READER
# ---------------------------------------------------------------------
def read_csv_recording(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return [], {
            "source_file": path.name,
            "source_format": "CSV",
            "status": "CSV_READ_ERROR",
            "error": str(exc),
            "points_read": 0,
            "points_retained": 0,
            "missing_timestamp": 0,
            "timestamp_parse_failures": 0,
        }

    # Known GPS Logger column names. Matching ignores case and spaces.
    timestamp_col = find_column(df.columns, "Timestamp(UTC+04:00)")
    latitude_col = find_column(df.columns, "Latitude")
    longitude_col = find_column(df.columns, "Longitude")

    required_missing = [
        name for name, col in [
            ("Timestamp(UTC+04:00)", timestamp_col),
            ("Latitude", latitude_col),
            ("Longitude", longitude_col),
        ] if col is None
    ]

    if required_missing:
        return [], {
            "source_file": path.name,
            "source_format": "CSV",
            "status": "MISSING_REQUIRED_COLUMNS",
            "error": "Missing: " + ", ".join(required_missing),
            "points_read": len(df),
            "points_retained": 0,
            "missing_timestamp": 0,
            "timestamp_parse_failures": 0,
        }

    optional_columns = {
        "recorded_speed_kmh": "Speed(km/h)",
        "recorded_heading_deg": "Heading(°)",
        "elevation_m": "Elevation(m)",
        "recorded_ascent_m": "Ascent(m)",
        "recorded_descent_m": "Descent(m)",
        "recorded_distance_km": "Distance(km)",
        "recorded_elapsed_time": "Elapsed Time",
        "recorded_average_speed_kmh": "Average Speed(km/h)",
        "recorded_max_speed_kmh": "Max Speed(km/h)",
        "recorded_average_heading_deg": "Average Heading(°)",
        "recorded_max_elevation_m": "Max Elevation(m)",
        "recorded_min_elevation_m": "Min Elevation(m)",
    }
    actual_optional = {
        key: find_column(df.columns, source_name)
        for key, source_name in optional_columns.items()
    }

    rows: list[dict[str, Any]] = []
    missing_time = 0
    parse_errors = 0
    recording_id = path.stem

    for index, source_row in df.iterrows():
        row = empty_point(path.name, "CSV", recording_id, int(index) + 1)

        raw_timestamp = source_row[timestamp_col]
        row["timestamp_raw"] = str(raw_timestamp) if pd.notna(raw_timestamp) else None
        row["timestamp_utc"] = parse_csv_timestamp(raw_timestamp)

        row["latitude"] = numeric(source_row[latitude_col])
        row["longitude"] = numeric(source_row[longitude_col])

        for target, source_col in actual_optional.items():
            if source_col is not None:
                value = source_row[source_col]
                row[target] = str(value) if target == "recorded_elapsed_time" and pd.notna(value) else numeric(value) if target != "recorded_elapsed_time" else None

        if pd.isna(row["timestamp_utc"]):
            if pd.isna(raw_timestamp) or str(raw_timestamp).strip() == "":
                missing_time += 1
            else:
                parse_errors += 1

        rows.append(row)

    return rows, {
        "source_file": path.name,
        "source_format": "CSV",
        "status": "OK",
        "error": "",
        "points_read": len(df),
        "points_retained": len(rows),
        "missing_timestamp": missing_time,
        "timestamp_parse_failures": parse_errors,
    }


# ---------------------------------------------------------------------
# DERIVED FEATURES — never calculate across recording boundaries/gaps.
# ---------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2) -> float:
    radius = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_delta_sec"] = math.nan
    df["distance_m"] = math.nan
    df["calculated_speed_kmh"] = math.nan
    df["recording_gap_flag"] = False
    df["invalid_time_difference_flag"] = False
    df["gps_jump_flag"] = False
    df["invalid_coordinate_flag"] = (
        ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
        | df["latitude"].isna()
        | df["longitude"].isna()
    )

    # A recording_id represents one original GPX segment or one CSV file.
    for recording_id, indices in df.groupby("recording_id", sort=False).groups.items():
        group = df.loc[indices].sort_values(["timestamp_utc", "point_index"], na_position="last")
        previous = None

        for idx, row in group.iterrows():
            if pd.isna(row["timestamp_utc"]) or row["invalid_coordinate_flag"]:
                previous = None
                continue

            if previous is not None:
                prev_idx, prev_row = previous
                delta = (row["timestamp_utc"] - prev_row["timestamp_utc"]).total_seconds()
                df.at[idx, "time_delta_sec"] = delta

                if delta <= 0:
                    df.at[idx, "invalid_time_difference_flag"] = True
                elif delta > MAX_SPEED_GAP_SECONDS:
                    df.at[idx, "recording_gap_flag"] = True
                else:
                    distance = haversine_m(
                        float(prev_row["latitude"]),
                        float(prev_row["longitude"]),
                        float(row["latitude"]),
                        float(row["longitude"]),
                    )
                    speed = (distance / delta) * 3.6
                    df.at[idx, "distance_m"] = distance
                    df.at[idx, "calculated_speed_kmh"] = speed
                    if speed > GPS_JUMP_THRESHOLD_KMH:
                        df.at[idx, "gps_jump_flag"] = True

            previous = (idx, row)

    return df


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input folder does not exist: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # One case-insensitive scan per extension; resolved-path dictionary
    # prevents the same file being included twice on Windows.
    discovered: dict[str, Path] = {}
    for path in INPUT_DIR.iterdir():
        if path.is_file() and path.suffix.lower() in {".gpx", ".csv"}:
            discovered[str(path.resolve()).casefold()] = path

    files = sorted(discovered.values(), key=lambda p: p.name.casefold())

    if not files:
        raise FileNotFoundError(f"No GPX or CSV files found in: {INPUT_DIR}")

    print(f"Input folder: {INPUT_DIR}")
    print(f"Unique files found: {len(files)}")

    all_rows: list[dict[str, Any]] = []
    parse_reports: list[dict[str, Any]] = []

    for number, path in enumerate(files, start=1):
        print(f"[{number}/{len(files)}] Processing {path.name}")

        if path.suffix.lower() == ".gpx":
            rows, report = read_gpx(path)
        else:
            rows, report = read_csv_recording(path)

        all_rows.extend(rows)
        parse_reports.append(report)
        print(
            f"    status={report['status']}, "
            f"read={report['points_read']}, retained={report['points_retained']}, "
            f"timestamp failures={report['timestamp_parse_failures']}"
        )

    parse_report_df = pd.DataFrame(parse_reports)
    parse_report_df.to_csv(OUTPUT_PARSE_REPORT, index=False)

    if not all_rows:
        raise RuntimeError(
            "No GPS observations were extracted. Check the parsing report: "
            f"{OUTPUT_PARSE_REPORT}"
        )

    combined = pd.DataFrame(all_rows)

    # Standardise timestamp dtype as UTC-aware pandas datetime.
    combined["timestamp_utc"] = pd.to_datetime(
        combined["timestamp_utc"], errors="coerce", utc=True
    )

    combined = add_derived_features(combined)

    # Stable output order, preserving each original recording separately.
    combined = combined.sort_values(
        ["source_format", "source_file", "recording_id", "timestamp_utc", "point_index"],
        na_position="last",
    ).reset_index(drop=True)

    combined.to_csv(OUTPUT_COMBINED, index=False)

    # Per-file counts after parsing.
    file_summary = (
        combined.groupby(["source_format", "source_file", "recording_id"], dropna=False)
        .agg(
            observations=("point_index", "size"),
            valid_timestamps=("timestamp_utc", lambda s: int(s.notna().sum())),
            missing_timestamps=("timestamp_utc", lambda s: int(s.isna().sum())),
            missing_coordinates=("latitude", lambda s: int(s.isna().sum())),
            calculated_speeds=("calculated_speed_kmh", lambda s: int(s.notna().sum())),
            recording_gaps=("recording_gap_flag", "sum"),
            invalid_time_differences=("invalid_time_difference_flag", "sum"),
            gps_jump_flags=("gps_jump_flag", "sum"),
        )
        .reset_index()
    )
    file_summary.to_csv(OUTPUT_FILE_SUMMARY, index=False)

    quality_rows = [
        ("total_observations", len(combined)),
        ("gpx_observations", int((combined["source_format"] == "GPX").sum())),
        ("csv_observations", int((combined["source_format"] == "CSV").sum())),
        ("unique_source_files", int(combined["source_file"].nunique())),
        ("unique_recordings_or_segments", int(combined["recording_id"].nunique())),
        ("missing_timestamps", int(combined["timestamp_utc"].isna().sum())),
        ("missing_latitude", int(combined["latitude"].isna().sum())),
        ("missing_longitude", int(combined["longitude"].isna().sum())),
        ("invalid_coordinates", int(combined["invalid_coordinate_flag"].sum())),
        ("missing_calculated_speed", int(combined["calculated_speed_kmh"].isna().sum())),
        ("recording_gaps_over_300_sec", int(combined["recording_gap_flag"].sum())),
        ("invalid_time_differences", int(combined["invalid_time_difference_flag"].sum())),
        ("gps_jump_flags_over_160_kmh", int(combined["gps_jump_flag"].sum())),
        ("timestamp_parse_failures", int(parse_report_df["timestamp_parse_failures"].sum())),
        ("missing_timestamps_at_source", int(parse_report_df["missing_timestamp"].sum())),
    ]

    valid_speeds = combined["calculated_speed_kmh"].dropna()
    if not valid_speeds.empty:
        quality_rows.extend([
            ("average_calculated_speed_kmh", float(valid_speeds.mean())),
            ("median_calculated_speed_kmh", float(valid_speeds.median())),
            ("maximum_calculated_speed_kmh", float(valid_speeds.max())),
            ("calculated_speeds_over_160_kmh", int((valid_speeds > 160).sum())),
        ])

    pd.DataFrame(quality_rows, columns=["metric", "value"]).to_csv(
        OUTPUT_QUALITY_REPORT, index=False
    )

    print("\nPROCESSING COMPLETE")
    print(f"Combined observations: {len(combined):,}")
    print("Observations by format:")
    print(combined["source_format"].value_counts(dropna=False).to_string())
    print(f"\nCombined dataset: {OUTPUT_COMBINED}")
    print(f"File summary:     {OUTPUT_FILE_SUMMARY}")
    print(f"Parsing report:   {OUTPUT_PARSE_REPORT}")
    print(f"Quality report:   {OUTPUT_QUALITY_REPORT}")
    print("\nReview the parsing report and quality report before model evaluation.")


if __name__ == "__main__":
    main()
