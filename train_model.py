import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# 1. Define Column Names (NASA C-MAPSS Format)
index_cols = ['unit_nr', 'time_cycles']
setting_cols = ['setting_1', 'setting_2', 'setting_3']
sensor_cols = [f's_{i}' for i in range(1, 22)]
col_names = index_cols + setting_cols + sensor_cols

print("Loading NASA C-MAPSS FD001 dataset...")

# 2. Load Data
# Assumes files are located inside a 'data' folder
train_path = os.path.join('data', 'train_FD001.txt')
test_path = os.path.join('data', 'test_FD001.txt')
rul_path = os.path.join('data', 'RUL_FD001.txt')

train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=col_names)
test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=col_names)
rul_df = pd.read_csv(rul_path, header=None, names=['RUL_actual'])

# 3. Target Variable Engineering (Calculate RUL for Training Data)
# RUL = Max Cycles for Engine - Current Cycle
max_cycles = train_df.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycles.columns = ['unit_nr', 'max_cycle']
train_df = train_df.merge(max_cycles, on='unit_nr', how='left')
train_df['RUL'] = train_df['max_cycle'] - train_df['time_cycles']
train_df.drop(columns=['max_cycle'], inplace=True)

# 4. Feature Selection
# Drop constant or near-zero variance sensors for clean feature set
features = setting_cols + sensor_cols

X_train = train_df[features]
y_train = train_df['RUL']

# 5. Prepare Test Data (Evaluating on the last recorded cycle for each engine)
test_last = test_df.groupby('unit_nr').last().reset_index()
X_test = test_last[features]
y_test = rul_df['RUL_actual']

# 6. Train Regression Model
print("Training Random Forest Regressor for RUL Prediction...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 7. Model Evaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance ---")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} cycles")
print(f"R² Score: {r2:.4f}")

# 8. Save Trained Model
os.makedirs('model', exist_ok=True)
model_path = os.path.join('model', 'rul_model.pkl')
joblib.dump(model, model_path)
print(f"\nModel successfully saved to {model_path}")
