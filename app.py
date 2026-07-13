import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model, scaler, and label encoder
with open('../model/maternal_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('../model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('../model/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        features = np.array([[
            float(data['age']),
            float(data['systolic_bp']),
            float(data['diastolic_bp']),
            float(data['bs']),
            float(data['body_temp']),
            float(data['heart_rate'])
        ]])

        scaled = scaler.transform(features)
        prediction = model.predict(scaled)
        probability = model.predict_proba(scaled).max() * 100
        risk_label = le.inverse_transform(prediction)[0]

        return jsonify({
            'risk': risk_label,
            'confidence': round(probability, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)
