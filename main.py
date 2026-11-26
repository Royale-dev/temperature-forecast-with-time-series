"""
Temperature Forecasting using LSTM
----------------------------------
Standalone Python version of the supplied notebook.

Expected dataset:
    data/DailyDelhiClimateTrain.csv

The script:
1. Loads and explores the Delhi climate dataset.
2. Trains a univariate LSTM using mean temperature.
3. Evaluates it on the held-out test period.
4. Trains a multivariate LSTM using mean temperature, humidity,
   wind speed and mean pressure.
5. Evaluates the multivariate model.
6. Forecasts the next 30 days recursively.
7. Saves plots, predictions and trained models under outputs/ and models/.

Run:
    python main.py
"""

from pathlib import Path
from datetime import timedelta
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping


# ----------------------------
# Configuration
# ----------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "DailyDelhiClimateTrain.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

TIME_STEPS = 60
TRAIN_RATIO = 0.75
EPOCHS = 100
BATCH_SIZE = 32
FUTURE_DAYS = 30

FEATURES = ["meantemp", "humidity", "wind_speed", "meanpressure"]


# ----------------------------
# Utility functions
# ----------------------------

def ensure_directories():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n  {DATA_PATH}\n\n"
            "Download DailyDelhiClimateTrain.csv and place it in the "
            "'data' folder. See data/README.md."
        )

    df = pd.read_csv(DATA_PATH)

    required = {"date", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


def build_model(n_features):
    model = Sequential([
        Input(shape=(TIME_STEPS, n_features)),
        LSTM(50, return_sequences=True),
        LSTM(64, return_sequences=False),
        Dense(32),
        Dense(16),
        Dense(n_features),
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mean_absolute_error"],
    )
    return model


def make_sequences(scaled_data, start_index, end_index, n_features):
    """Create sequences whose target indices are [start_index, end_index)."""
    x, y = [], []

    for i in range(start_index, end_index):
        x.append(scaled_data[i - TIME_STEPS:i, :n_features])
        y.append(scaled_data[i, :n_features])

    return np.asarray(x), np.asarray(y)


def evaluate_predictions(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    return rmse, mae


def plot_training_history(history, filename, title):
    plt.figure(figsize=(12, 7))
    plt.plot(history.history["loss"], label="Mean Squared Error")
    plt.plot(
        history.history["mean_absolute_error"],
        label="Mean Absolute Error",
    )
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def save_metrics(filename, metrics):
    with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)


# ----------------------------
# Univariate model
# ----------------------------

def run_univariate(df):
    print("\n" + "=" * 60)
    print("UNIVARIATE LSTM: MEAN TEMPERATURE")
    print("=" * 60)

    data = df[["meantemp"]].values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    train_size = int(len(data) * TRAIN_RATIO)

    # Only use training data to fit the model sequences.
    x_train, y_train = make_sequences(
        scaled,
        TIME_STEPS,
        train_size,
        1,
    )

    # Test sequences use the final 60 training observations as context.
    x_test, y_test_scaled = make_sequences(
        scaled,
        train_size,
        len(data),
        1,
    )

    print(f"Train samples: {len(x_train)}")
    print(f"Test samples : {len(x_test)}")
    print(f"Input shape  : {x_train.shape}")

    model = build_model(1)
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1,
    )

    plot_training_history(
        history,
        "univariate_training.png",
        "Univariate LSTM Training",
    )

    predictions_scaled = model.predict(x_test, verbose=0)

    predictions = scaler.inverse_transform(predictions_scaled)
    actual = scaler.inverse_transform(y_test_scaled)

    rmse, mae = evaluate_predictions(actual, predictions)

    print(f"\nUnivariate RMSE: {rmse:.4f}")
    print(f"Univariate MAE : {mae:.4f}")

    result = pd.DataFrame(
        {
            "Date": df.index[train_size:],
            "Actual": actual.flatten(),
            "Prediction": predictions.flatten(),
        }
    )
    result.to_csv(OUTPUT_DIR / "univariate_predictions.csv", index=False)

    plt.figure(figsize=(16, 6))
    plt.plot(df.index[:train_size], df["meantemp"].iloc[:train_size],
             label="Train")
    plt.plot(df.index[train_size:], actual.flatten(), label="Test")
    plt.plot(df.index[train_size:], predictions.flatten(),
             label="Predictions")
    plt.title("Mean Temperature Prediction")
    plt.xlabel("Date")
    plt.ylabel("Temperature")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "univariate_prediction.png", dpi=150)
    plt.close()

    model.save(MODEL_DIR / "univariate_lstm.keras")

    save_metrics(
        "univariate_metrics.json",
        {"rmse": float(rmse), "mae": float(mae)},
    )

    return model, scaler


# ----------------------------
# Multivariate model
# ----------------------------

def run_multivariate(df):
    print("\n" + "=" * 60)
    print("MULTIVARIATE LSTM")
    print("=" * 60)

    data = df[FEATURES].values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    train_size = int(len(data) * TRAIN_RATIO)
    n_features = len(FEATURES)

    x_train, y_train = make_sequences(
        scaled,
        TIME_STEPS,
        train_size,
        n_features,
    )

    x_test, y_test_scaled = make_sequences(
        scaled,
        train_size,
        len(data),
        n_features,
    )

    print(f"Train samples: {len(x_train)}")
    print(f"Test samples : {len(x_test)}")
    print(f"Input shape  : {x_train.shape}")

    model = build_model(n_features)
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1,
    )

    plot_training_history(
        history,
        "multivariate_training.png",
        "Multivariate LSTM Training",
    )

    predictions_scaled = model.predict(x_test, verbose=0)

    # IMPORTANT: inverse-transform both actual and predictions.
    predictions = scaler.inverse_transform(predictions_scaled)
    actual = scaler.inverse_transform(y_test_scaled)

    metrics = {}
    for i, feature in enumerate(FEATURES):
        rmse, mae = evaluate_predictions(actual[:, i], predictions[:, i])
        metrics[feature] = {
            "rmse": float(rmse),
            "mae": float(mae),
        }
        print(f"{feature:12s} RMSE={rmse:.4f}  MAE={mae:.4f}")

    result = pd.DataFrame(
        predictions,
        columns=[f"{f}_prediction" for f in FEATURES],
    )
    actual_df = pd.DataFrame(
        actual,
        columns=[f"{f}_actual" for f in FEATURES],
    )

    result.insert(0, "Date", df.index[train_size:])
    result = pd.concat(
        [result[["Date"]], actual_df, result.drop(columns=["Date"])],
        axis=1,
    )
    result.to_csv(
        OUTPUT_DIR / "multivariate_predictions.csv",
        index=False,
    )

    model.save(MODEL_DIR / "multivariate_lstm.keras")
    save_metrics("multivariate_metrics.json", metrics)

    return model, scaler, scaled, train_size


# ----------------------------
# 30-day recursive forecast
# ----------------------------

def forecast_future(model, scaler, scaled_data, last_date, days):
    print("\n" + "=" * 60)
    print(f"FORECASTING NEXT {days} DAYS")
    print("=" * 60)

    n_features = scaled_data.shape[1]

    # Last 60 observations are the initial sequence.
    window = scaled_data[-TIME_STEPS:].copy()
    forecasts_scaled = []
    dates = []

    for day in range(1, days + 1):
        model_input = window.reshape(1, TIME_STEPS, n_features)

        next_scaled = model.predict(model_input, verbose=0)[0]
        forecasts_scaled.append(next_scaled)

        # Feed ALL predicted features back into the next timestep.
        window = np.vstack([window[1:], next_scaled])

        dates.append(last_date + timedelta(days=day))

    forecasts = scaler.inverse_transform(np.asarray(forecasts_scaled))

    forecast_df = pd.DataFrame(forecasts, columns=FEATURES)
    forecast_df.insert(0, "Date", dates)

    forecast_df.to_csv(
        OUTPUT_DIR / "30_day_forecast.csv",
        index=False,
    )

    return forecast_df


def plot_forecast(df, forecast_df):
    fig, axes = plt.subplots(2, 2, figsize=(20, 10))

    for ax, feature in zip(axes.flat, FEATURES):
        ax.plot(df.index, df[feature], label="Historical")
        ax.plot(
            forecast_df["Date"],
            forecast_df[feature],
            label="30-day Forecast",
        )
        ax.set_title(feature)
        ax.set_xlabel("Date")
        ax.set_ylabel(feature)
        ax.legend()

    fig.suptitle("Next 30 Days Forecast", fontsize=18)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "30_day_forecast.png", dpi=150)
    plt.close()


# ----------------------------
# Main
# ----------------------------

def main():
    ensure_directories()

    print("Loading dataset...")
    df = load_data()

    print("\nDataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst five rows:")
    print(df.head())

    # Basic historical plots.
    for feature in FEATURES:
        plt.figure(figsize=(15, 6))
        df[feature].plot()
        plt.title(feature.replace("_", " ").title())
        plt.xlabel("Date")
        plt.ylabel(feature)
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / f"historical_{feature}.png",
            dpi=150,
        )
        plt.close()

    run_univariate(df)

    model2, scaler2, scaled2, _ = run_multivariate(df)

    forecast_df = forecast_future(
        model2,
        scaler2,
        scaled2,
        df.index[-1],
        FUTURE_DAYS,
    )

    plot_forecast(df, forecast_df)

    print("\nForecast:")
    print(forecast_df.to_string(index=False))

    print("\nDone!")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(f"Models saved to : {MODEL_DIR}")


if __name__ == "__main__":
    main()
