from flask import Flask, request, jsonify
import joblib
import pandas as pd
from feature_engineering_day import data_preprocessing


model_weight = joblib.load('energy_model_weight.joblib')

app = Flask('energy_prediction')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    dates = pd.to_datetime(file['SETTLEMENT_DATE'])
    start = dates.min().strftime('%Y-%m-%d')
    end = dates.max().strftime('%Y-%m-%d')
    df= data_preprocessing(file, start, end,True)
    feature = ['dow_mon','dow_tue','dow_wed','dow_thu','dow_fri','dow_sat','dow_sun',
           'is_weekend','total_ytd_flow','renew_ytd_generation',
           'final_ytd_demand','same_last_week_demand']

    df = df.dropna(subset=feature)
    X_test = df[feature]
    pred = model_weight.predict(X_test)
    prob = model_weight.predict_proba(X_test)[:, 1]
    return jsonify({
        'prediction': [int(p) for p in pred],
        'probability': [float(p) for p in prob],
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9696)