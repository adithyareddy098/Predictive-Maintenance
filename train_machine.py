import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

print("Loading Manufacturing Equipment dataset...")
# Make sure it points to your data folder!
df = pd.read_csv('data/predictive_maintenance.csv')

# --- 1. ENGINEER THE "CYCLES LEFT" TARGET (RUL) ---
print("Analyzing tool wear to calculate Remaining Useful Life (Cycles)...")

# Find every time the machine resets (tool wear drops)
resets = df[df['Tool wear [min]'] < df['Tool wear [min]'].shift(1)].index

# Group the data into individual machine "Runs"
run_ids = np.zeros(len(df))
current_run = 1
for i in range(len(df)):
    if i in resets:
        current_run += 1
    run_ids[i] = current_run
df['Run_ID'] = run_ids

# Calculate exactly how many cycles are left in the current run before failure
df['Cycles_Left'] = df.groupby('Run_ID')['Run_ID'].transform('size') - df.groupby('Run_ID').cumcount() - 1

# --- 2. SELECT FEATURES ---
features = ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
X = df[features].copy()

# Convert equipment Type (L, M, H) to numbers so the AI can read it
X['Type'] = X['Type'].map({'L': 0, 'M': 1, 'H': 2})
y = df['Cycles_Left']

# --- 3. TRAIN REGRESSION MODEL ---
print("Training AI Regressor to predict Cycles Left...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X, y)

# Evaluate Performance
y_pred = model.predict(X)
print(f"Model Error Margin: +/- {mean_absolute_error(y, y_pred):.2f} cycles")

# --- 4. SAVE MODEL ---
os.makedirs('model', exist_ok=True)
model_path = os.path.join('model', 'machine_model.pkl')
joblib.dump(model, model_path)
print(f"Model successfully saved to {model_path}")