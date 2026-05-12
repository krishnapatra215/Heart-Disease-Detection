import os
import csv
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

app = Flask(__name__, template_folder='.', static_folder='.')
CORS(app)

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "heart_disease_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "heart_scaler.pkl")
LOG_FILE = os.path.join(BASE_DIR, "clinical_history.csv")

# --- LOAD ASSETS ---
try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["model"]
    feature_names = model_data["feature_names"]
    scaler = joblib.load(SCALER_PATH)
    print(f"✓ System Online. Expected Features: {len(feature_names)}")
except Exception as e:
    print(f"CRITICAL ERROR LOADING MODEL: {e}")
    model = None

# --- PAGE ROUTES ---
# These routes match the links in your navigation bar

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health_page():
    return render_template('health.html')

@app.route('/doctor')
def doctor_page():
    return render_template('doctor.html')

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/symptoms')
def symptoms_page():
    return render_template('symptoms.html')

@app.route('/medicine')
def medicine_page():
    return render_template('medicine.html')

# --- ML PREDICTION ROUTE ---

@app.route('/predict', methods=['POST'])
def predict():
    if not model: 
        return jsonify({"status": "error", "message": "ML Model not loaded on server"}), 500

    try:
        data = request.get_json()
        
        # 1. Align input data with model's trained feature order
        ordered_list = [float(data.get(col, 0)) for col in feature_names]
        input_df = pd.DataFrame([ordered_list], columns=feature_names)
        
        # 2. Transform data
        try:
            input_scaled = scaler.transform(input_df)
        except:
            input_scaled = input_df # Fallback if scaler fails

        # 3. Get Probabilities
        probs = model.predict_proba(input_scaled)[0]
        
        # --- LABEL MAPPING ---
        # Medical models often treat Index 0 as 'Healthy' and Index 1 as 'Disease'
        prob_0 = float(probs[0]) # Low Risk Probability
        prob_1 = float(probs[1]) # High Risk Probability

        # Logic: If Prob(Class 0) is higher than 50%, it's Low Risk
        if prob_0 > 0.5:
            res_label = "Low Risk"
            icon = "✅ Low Risk"
            color = "#22c55e"
            display_prob = prob_0
        else:
            res_label = "High Risk"
            icon = "⚠️ High Risk"
            color = "#ef4444"
            display_prob = prob_1

        # Terminal Debugging
        print(f"--- PREDICTION RUN ---")
        print(f"Raw Probabilities: [0: {prob_0:.2%}, 1: {prob_1:.2%}]")
        print(f"Result: {res_label}")

        # 4. Save to CSV
        try:
            with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(ordered_list + [res_label, f"{display_prob:.1%}"])
        except: 
            pass 

        return jsonify({
            "status": "success",
            "resultText": icon,
            "themeColor": color,
            "probability": f"{display_prob:.1%}"
        })

    except Exception as e:
        print(f"Crash: {e}")
        return jsonify({"status": "error", "message": str(e)}), 400

# --- STATIC FILE SERVING ---
@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('.', filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)