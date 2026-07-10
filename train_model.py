"""
train_model.py
----------------
Trains a Linear Regression model on Housing.csv using LabelEncoder
for categorical columns (mainroad, guestroom, basement, hotwaterheating,
airconditioning, prefarea, furnishingstatus).

Saves two files needed by app.py:
  - linear_regression_model.pkl   (trained LinearRegression model)
  - label_encoders.pkl            (dict of fitted LabelEncoders, one per column)

Run this once:
    python train_model.py
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv("Housing.csv")

# ---------------------------------------------------------
# 2. Label-encode categorical columns
# ---------------------------------------------------------
le_mainroad = LabelEncoder()
le_guestroom = LabelEncoder()
le_basement = LabelEncoder()
le_hotwaterheating = LabelEncoder()
le_airconditioning = LabelEncoder()
le_prefarea = LabelEncoder()
le_furnishingstatus = LabelEncoder()

df["mainroad"] = le_mainroad.fit_transform(df["mainroad"])
df["guestroom"] = le_guestroom.fit_transform(df["guestroom"])
df["basement"] = le_basement.fit_transform(df["basement"])
df["hotwaterheating"] = le_hotwaterheating.fit_transform(df["hotwaterheating"])
df["airconditioning"] = le_airconditioning.fit_transform(df["airconditioning"])
df["prefarea"] = le_prefarea.fit_transform(df["prefarea"])
df["furnishingstatus"] = le_furnishingstatus.fit_transform(df["furnishingstatus"])

encoders = {
    "mainroad": le_mainroad,
    "guestroom": le_guestroom,
    "basement": le_basement,
    "hotwaterheating": le_hotwaterheating,
    "airconditioning": le_airconditioning,
    "prefarea": le_prefarea,
    "furnishingstatus": le_furnishingstatus,
}

# ---------------------------------------------------------
# 3. Features / target
# ---------------------------------------------------------
X = df.drop(["price"], axis=1)
y = df["price"]

# ---------------------------------------------------------
# 4. Train-test split + fit Linear Regression
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R^2 Score:", r2)
print(f"Accuracy: {r2 * 100:.2f}%")

# ---------------------------------------------------------
# 6. Save model + encoders + the exact feature column order
#    (Streamlit app needs this order to build prediction rows correctly)
# ---------------------------------------------------------
with open("linear_regression_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

with open("feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("\nSaved linear_regression_model.pkl, label_encoders.pkl and feature_columns.pkl successfully.")
