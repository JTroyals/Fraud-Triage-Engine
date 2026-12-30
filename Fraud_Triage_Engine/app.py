import os
import streamlit as st
import joblib
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
# Load the model and threshold
model = joblib.load(os.path.join(current_dir, "fraud_detection_model.pkl"))
threshold = joblib.load(os.path.join(current_dir, "best_threshold.pkl"))

st.set_page_config(page_title="Fraud Detection System")

st.title("Real-Time Mobile Money Fraud Detection")
st.write("Enter transaction details below to check for fraud.")

# Input fields
step = st.number_input("Step (Time step)", min_value=1, value=1)
transaction_type = st.selectbox(
    "Transaction Type",
    options=["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
)
amount = st.number_input("Amount", min_value=0.0, value=1000.0)

# Encode transaction type
type_mapping = {
    "PAYMENT": 0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT": 3,
    "CASH_IN": 4
}
type_encoded = type_mapping[transaction_type]

# Predict button
if st.button("Check for Fraud"):
    # Create input for the model
    input_data = np.array([[step, type_encoded, amount]])
    
    # Get probability
    fraud_probability = model.predict_proba(input_data)[0][1]
    
    # Apply threshold
    is_fraud = fraud_probability >= threshold

    # Display results
    st.subheader("Prediction Result")
    
    if is_fraud:
        st.error("Fraud Detected!")
    else:
        st.success("Legitimate Transaction")
    
    st.write(f"**Fraud Probability:** {fraud_probability:.2%}")
    st.write(f"**Threshold Used:** {threshold}")