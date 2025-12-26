import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path

from feature_selection import select_features


def train_linear():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_features.csv"

    # Load data
    df = pd.read_csv(DATA_PATH)

    # Feature selection
    top_features, _ = select_features(df)
    X = df[top_features]
    y = df["total load actual"]

    # Scaling
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict
    y_pred_scaled = model.predict(X_test)

    y_pred = scaler_y.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).ravel()

    y_test_actual = scaler_y.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()

    # Metrics
    rmse = mean_squared_error(y_test_actual, y_pred) ** 0.5
    r2 = r2_score(y_test_actual, y_pred)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_actual[:100], label="Actual")
    plt.plot(y_pred[:100], label="Predicted (Linear)")
    plt.legend()
    plt.title("Linear Regression Forecast")
    plt.savefig(PROJECT_ROOT / "results" / "linear_regression_forecast.png")
    plt.close()

    return rmse, r2


if __name__ == "__main__":
    print(train_linear())