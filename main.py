from pathlib import Path

from src.data_prep import build_hourly_dataset
from src.eda import create_eda_charts
from src.train import train_and_evaluate


ROOT = Path(__file__).resolve().parent


def main():
    raw_dir = ROOT / "data" / "raw"
    processed_dir = ROOT / "data" / "processed"
    output_dir = ROOT / "outputs"
    model_dir = ROOT / "models"

    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/3] Preparing hourly demand data...")
    hourly_data = build_hourly_dataset(raw_dir, processed_dir)

    print("\n[2/3] Creating exploratory data analysis charts...")
    create_eda_charts(hourly_data, output_dir)

    print("\n[3/3] Training and evaluating models...")
    train_and_evaluate(
        hourly_data=hourly_data,
        model_dir=model_dir,
        output_dir=output_dir,
    )

    print("\nProject run completed.")
    print(f"Processed data: {processed_dir}")
    print(f"Charts and metrics: {output_dir}")
    print(f"Saved model: {model_dir / 'demand_model.joblib'}")


if __name__ == "__main__":
    main()
