# House Price Prediction — Linear Regression + Streamlit

Uses your exact Linear Regression + LabelEncoder approach, wrapped in a
Streamlit UI for interactive predictions.

## Files
- `Housing.csv` — dataset
- `train_model.py` — your training logic (LabelEncoder + LinearRegression),
  saves 3 files: `linear_regression_model.pkl`, `label_encoders.pkl`,
  `feature_columns.pkl`
- `app.py` — Streamlit app that loads those 3 files and predicts
- `requirements.txt` — dependencies

## How to run (VS Code)

1. Open this folder in VS Code, open a terminal.
2. (Recommended) create a virtual env:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```
3. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Train the model once — this creates the 3 `.pkl` files the app needs:
   ```bash
   python train_model.py
   ```
   Expected output:
   ```
   Mean Absolute Error (MAE): ...
   R^2 Score: 0.6495
   Accuracy: 64.95%
   Saved linear_regression_model.pkl, label_encoders.pkl and feature_columns.pkl successfully.
   ```
5. Launch the app:
   ```bash
   streamlit run app.py
   ```
   It opens automatically at `http://localhost:8501`.

## Why 3 pkl files instead of 1?

Your original code label-encodes each categorical column with its own
`LabelEncoder` (`le_mainroad`, `le_guestroom`, etc.), then predicts by
re-using those same fitted encoders on new input — exactly like your
`sample_data` prediction block at the end of your notebook. The Streamlit
app reproduces that exact block:
- `label_encoders.pkl` → the fitted encoders (so dropdowns show the exact
  valid options and transform values the same way as training)
- `feature_columns.pkl` → the exact column order `X` was trained on, so
  the app never accidentally feeds columns in the wrong order
- `linear_regression_model.pkl` → your trained model

## Common errors this avoids
- **"could not convert string to float"** → happens if you forget to encode
  a categorical column before predicting. The app always encodes every
  input through the same fitted `LabelEncoder`s used in training.
- **Feature order mismatch** → the app builds the prediction row and then
  reorders it via `feature_columns.pkl` to guarantee it matches training.
- **Unseen category values** → the dropdowns are populated directly from
  `encoders[col].classes_`, so a user can never select a value the encoder
  wasn't trained on.
