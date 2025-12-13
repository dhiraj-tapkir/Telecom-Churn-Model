from flask import Flask, request, jsonify , render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/rf_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/gender_label_encoder.pkl', 'rb') as f:
    gender_le = pickle.load(f)
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/Contract_label_encoder.pkl', 'rb') as f:
    Contract_le = pickle.load(f)
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/paymentmethod_label_encoder.pkl', 'rb') as f:
    paymentmethod_le = pickle.load(f)        

@app.route('/HOME', methods=['GET'])
def HOME(): 
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    gender: Male/Female,
    Contract: Month-to-month/One year/Two year,
    PaperlessBilling: Yes/No,
    PaymentMethod: Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic),
    tenure: int,
    MonthlyCharges: float,
    TotalCharges: float

    sample input:
    {
        "gender": "Female",
        "tenure": 5,
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 350.5
    }    
    """
    data = request.get_json(force=True)

    # Encode categorical inputs
    gender = gender_le.transform([data["gender"]])
    Contract = Contract_le.transform([data["Contract"]])
    payment_method = paymentmethod_le.transform([data["PaymentMethod"]])

    # Numeric + binary features
    paperless_billing = 1 if data["PaperlessBilling"].lower() == "yes" else 0
    tenure = float(data["tenure"])
    monthly_charges = float(data["MonthlyCharges"])
    total_charges = float(data["TotalCharges"])

    # 👉 Use NumPy array instead of DataFrame
    feature_names = [
    'tenure',
    'PaperlessBilling',
    'MonthlyCharges',
    'TotalCharges',
    'gender_numerical',
    'Contract_numerical',
    'Payment_method_numerical'
    ]

    features = pd.DataFrame([[
    tenure,
    paperless_billing,
    monthly_charges,
    total_charges,
    gender[0],
    Contract[0],
    payment_method[0]
    ]], columns=feature_names)

    prediction = model.predict(features)

    result = "Customer is likely to churn" if prediction[0] == 1 else "Customer is likely to stay"

    return jsonify(
            {
                "prediction": int(prediction[0]),
                "result": result
            }
    )        
if __name__ == '__main__':
    app.run(debug=True)

