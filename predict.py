from tensorflow.keras.models import load_model

model = load_model("models/multivariate_lstm.keras")

print("Model loaded successfully!")
model.summary()