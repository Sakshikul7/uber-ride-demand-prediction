from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


def create_eda_charts(data, output_dir: Path) -> None:
    sns.set_theme()

    # Total recorded pickups by hour of day.
    hourly_pattern = (
        data.groupby("hour")["ride_count"]
        .sum()
        .reindex(range(24), fill_value=0)
    )

    plt.figure(figsize=(10, 5))
    sns.lineplot(x=hourly_pattern.index, y=hourly_pattern.values, marker="o")
    plt.title("Recorded Uber Pickups by Hour")
    plt.xlabel("Hour of day")
    plt.ylabel("Number of pickups")
    plt.xticks(range(24))
    plt.tight_layout()
    plt.savefig(output_dir / "pickups_by_hour.png", dpi=150)
    plt.close()

    # Total recorded pickups by day of week.
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekday_pattern = (
        data.groupby("day_of_week")["ride_count"]
        .sum()
        .reindex(range(7), fill_value=0)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(x=weekday_names, y=weekday_pattern.values)
    plt.title("Recorded Uber Pickups by Day of Week")
    plt.xlabel("Day")
    plt.ylabel("Number of pickups")
    plt.tight_layout()
    plt.savefig(output_dir / "pickups_by_weekday.png", dpi=150)
    plt.close()

    # Show the busiest approximate zones in the dataset.
    zone_demand = (
        data.groupby(["zone_lat", "zone_lon"])["ride_count"]
        .sum()
        .nlargest(15)
        .sort_values()
    )

    labels = [
        f"{lat:.2f}, {lon:.2f}"
        for lat, lon in zone_demand.index
    ]

    plt.figure(figsize=(10, 7))
    plt.barh(labels, zone_demand.values)
    plt.title("15 Busiest Approximate Pickup Zones")
    plt.xlabel("Recorded pickups")
    plt.ylabel("Rounded latitude, longitude")
    plt.tight_layout()
    plt.savefig(output_dir / "top_pickup_zones.png", dpi=150)
    plt.close()

    print(f"EDA charts saved in {output_dir}")
