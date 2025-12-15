from weather_forecast.data.fetcher import fetch_and_save_dataset
from weather_forecast.data.uploader import upload_dataset_to_clearml
from weather_forecast.config.data_config import FILE_NAME


def main():
    print("Fetching dataset...")
    df = fetch_and_save_dataset(FILE_NAME)
    print(f"Fetched {len(df)} records.")
    print(df.head())
    
    print("\nUploading to ClearML...")
    dataset = upload_dataset_to_clearml(FILE_NAME)
    print("Done.")


if __name__ == "__main__":
    main()
