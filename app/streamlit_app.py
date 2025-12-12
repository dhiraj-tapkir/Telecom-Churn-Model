import streamlit as st
import pickle
import numpy as np
import pandas as pd 

# Load the trained model and label encoders
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/rf_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/gender_label_encoder.pkl', 'rb') as f:
    gender_le = pickle.load(f)              
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/Contract_label_encoder.pkl', 'rb') as f:
    Contract_le = pickle.load(f)              
with open('/Users/dhirajtapkir/Study/ML/DATA_SCIENCE_PROJECT/Model/version1/paymentmethod_label_encoder.pkl', 'rb') as f:
    paymentmethod_le = pickle.load(f)   

st.title("Telecom Customer Churn Prediction")

gender = st.selectbox("Gender", ["Male", "Female"])
tenure = st.number_input("Tenure (in months)", min_value=0, max_value=72, value=1)
Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=0.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=0.0)

if st.button("Predict Churn"):

    # Encode categorical inputs 
    gender_encoded = gender_le.transform([gender])[0]
    Contract_encoded = Contract_le.transform([Contract])[0]
    payment_method_encoded = paymentmethod_le.transform([payment_method])[0]    

    # Convert PaperlessBilling to binary
    paperless_billing_binary = 1 if paperless_billing.lower() == "yes" else 0

    features = np.array([[
        gender_encoded,
        tenure,
        Contract_encoded,
        paperless_billing_binary,
        payment_method_encoded,
        monthly_charges,
        total_charges
    ]])    
    
    prediction = model.predict(features)
    
    if prediction[0] == 1:
        st.write("The customer is likely to churn.")
    else:
        st.write("The customer is not likely to churn.")

