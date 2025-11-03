from flask import Flask, render_template, request
import pickle
import os
import numpy as np

app = Flask(__name__)

# Load model and scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'gdp_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        inputs = [float(request.form[f]) for f in [
            'exports', 'gov_exp', 'trade_share', 'inflation', 'gdp_lag1'
        ]]
        X_scaled = scaler.transform([inputs])
        prediction = model.predict(X_scaled)[0]
        return render_template('index.html', prediction_text=f'Predicted GDP per Capita: ₹{prediction:.2f}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    app.run(debug=True)
