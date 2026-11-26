# Temperature Forecasting using LSTM

This folder is a standalone Python version of the supplied
`temperature-forecasting-using-lstm.ipynb`.

## Project structure

```text
temperature_forecasting_lstm/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── README.md
├── models/
└── outputs/
```

## 1. Install Python

Python 3.10–3.12 is recommended.

## 2. Create a virtual environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Add the dataset

Put:

```text
DailyDelhiClimateTrain.csv
```

inside:

```text
data/
```

The CSV must contain:

- `date`
- `meantemp`
- `humidity`
- `wind_speed`
- `meanpressure`

See `data/README.md` for the expected dataset.

## 5. Run

From the project folder:

```bash
python main.py
```

The script trains:

1. A univariate LSTM using only mean temperature.
2. A multivariate LSTM using mean temperature, humidity,
   wind speed and mean pressure.

It then generates a recursive 30-day forecast.

## Outputs

Generated files are placed in `outputs/`:

- `historical_*.png`
- `univariate_training.png`
- `univariate_prediction.png`
- `univariate_predictions.csv`
- `univariate_metrics.json`
- `multivariate_training.png`
- `multivariate_predictions.csv`
- `multivariate_metrics.json`
- `30_day_forecast.csv`
- `30_day_forecast.png`

Trained Keras models are placed in `models/`.

## Notes

The original notebook had a few issues that were corrected in this
standalone version:

- The original RMSE calculation was not actually RMSE; this version
  uses `sqrt(mean((actual - prediction)^2))`.
- The multivariate predictions are inverse-scaled before evaluation.
- The recursive forecast feeds all four predicted features back into
  the next timestep instead of only the first feature.
- The 30-day forecast starts on the day after the last observed date.
- Training sequences are created from the training period, avoiding
  unnecessary leakage from future observations.
- Early stopping is used to avoid automatically running all 100 epochs
  when validation loss stops improving.

To match the original notebook more literally, remove the
`EarlyStopping` callback and set the sequence construction accordingly.
