import pandas as pd

def preprocess_data(
    energy_path="data/raw/energy_dataset.csv",
    weather_path="data/raw/weather_features.csv",
    output_path="data/processed/merged_features.csv"
):
    # Load data
    df_energy = pd.read_csv(energy_path)
    df_weather = pd.read_csv(weather_path)

    # Convert timestamps to UTC
    df_energy["time"] = pd.to_datetime(df_energy["time"], utc=True)
    df_weather["dt_iso"] = pd.to_datetime(df_weather["dt_iso"], utc=True)

    # Aggregate weather features
    weather_agg = (
        df_weather
        .groupby("dt_iso")[[
            "temp", "pressure", "humidity",
            "wind_speed", "rain_1h", "clouds_all"
        ]]
        .mean()
        .reset_index()
        .set_index("dt_iso")
        .rolling("3H")
        .mean()
        .reset_index()
    )

    # Select energy columns
    energy_cols = [
        "time", "total load actual",
        "generation biomass",
        "generation fossil brown coal/lignite",
        "generation fossil hard coal",
        "generation nuclear",
        "generation wind onshore",
        "generation wind offshore"
    ]
    df_energy = df_energy[energy_cols]

    # Merge
    df_merged = (
        pd.merge(df_energy, weather_agg, left_on="time", right_on="dt_iso")
        .drop(columns=["dt_iso"])
        .dropna()
    )

    # Outlier clipping by percentile
    df_merged = df_merged.clip(
        lower=df_merged.quantile(0.01),
        upper=df_merged.quantile(0.99),
        axis=1
    )

    df_merged.to_csv(output_path, index=False)
    print(f"Saved processed data to {output_path}")

    return df_merged


if __name__ == "__main__":
    preprocess_data()
