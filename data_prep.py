from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["Date/Time", "Lat", "Lon", "Base"]


def load_raw_files(raw_dir: Path) -> pd.DataFrame:
    csv_files = sorted(raw_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. "
            "Download the Uber CSV files and place them in data/raw/."
        )

    frames = []
    for file_path in csv_files:
        print(f"Reading {file_path.name}...")
        frame = pd.read_csv(file_path)

        missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(
                f"{file_path.name} is missing expected columns: {missing}"
            )

        frames.append(frame[REQUIRED_COLUMNS].copy())

    return pd.concat(frames, ignore_index=True)


def build_hourly_dataset(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    data = load_raw_files(raw_dir)

    # Convert the fields used in this analysis to appropriate data types.
    data["Date/Time"] = pd.to_datetime(data["Date/Time"], errors="coerce")
    data["Lat"] = pd.to_numeric(data["Lat"], errors="coerce")
    data["Lon"] = pd.to_numeric(data["Lon"], errors="coerce")
    data["Base"] = data["Base"].astype("string").str.strip()

    # Remove rows that cannot be used in the analysis.
    data = data.dropna(subset=["Date/Time", "Lat", "Lon"])
    data = data[
        data["Lat"].between(-90, 90)
        & data["Lon"].between(-180, 180)
    ].copy()

    if data.empty:
        raise ValueError("No valid records remain after cleaning.")

    # Round coordinates to create approximate pickup zones.
    data["zone_lat"] = data["Lat"].round(2)
    data["zone_lon"] = data["Lon"].round(2)

    # Count pickups in each zone and hour.
    data["pickup_hour"] = data["Date/Time"].dt.floor("h")

    hourly = (
        data.groupby(
            ["pickup_hour", "zone_lat", "zone_lon"],
            observed=True,
        )
        .size()
        .reset_index(name="ride_count")
    )

    hourly["hour"] = hourly["pickup_hour"].dt.hour
    hourly["day_of_week"] = hourly["pickup_hour"].dt.dayofweek
    hourly["month"] = hourly["pickup_hour"].dt.month
    hourly["is_weekend"] = (
        hourly["day_of_week"] >= 5
    ).astype("int8")

    hourly = hourly.sort_values("pickup_hour").reset_index(drop=True)

    output_file = processed_dir / "hourly_demand.csv"
    hourly.to_csv(output_file, index=False)

    print(f"Raw valid pickup records: {len(data):,}")
    print(f"Hourly zone observations: {len(hourly):,}")
    print(f"Saved processed data to: {output_file}")

    return hourly
