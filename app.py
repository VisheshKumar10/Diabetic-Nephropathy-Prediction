from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and encoder
model = joblib.load('model.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {
            'Sex': request.form['Sex'],
            'Age': float(request.form['Age']),
            'Diabetes duration (y)': float(request.form['Duration']),
            'Diabetic retinopathy (DR)': int(request.form['DR']),
            'Smoking': int(request.form['Smoking']),
            'BMI (kg/m2)': float(request.form['BMI']),
            'SBP (mmHg)': float(request.form['SBP']),
            'DBP (mmHg)': float(request.form['DBP']),
            'HbA1c (%)': float(request.form['HbA1c']),
            'FBG (mmol/L)': float(request.form['FBG']),
            'TG（mmoll）': float(request.form['TG'])
        }

        df = pd.DataFrame([data])
        df['Sex'] = le.transform(df['Sex'])

        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]

        if prediction == 1:
            result = f" Person is likely to have Diabetic Nephropathy (Probability: {probability:.2%})"
        else:
            result = f" Person is unlikely to have Diabetic Nephropathy (Probability: {probability:.2%})"

        return render_template('index.html', result=result)

    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
