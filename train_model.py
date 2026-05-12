import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 1. Load the dataset
try:
    df = pd.read_csv("heart_disease_data.csv")
    print("✓ Dataset loaded.")
except Exception as e:
    print(f"Error: Make sure 'heart_disease_data.csv' is in this folder. {e}")

# 2. Prepare Data
X = df.drop('target', axis=1)
y = df['target']

# 3. Create and save the Scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "heart_scaler.pkl")

# 4. Train and save the Model
model = LogisticRegression()
model.fit(X_scaled, y)

model_payload = {
    "model": model,
    "feature_names": X.columns.tolist()
}
joblib.dump(model_payload, "heart_disease_model.pkl")

print("✓ SUCCESS: heart_disease_model.pkl and heart_scaler.pkl created!")