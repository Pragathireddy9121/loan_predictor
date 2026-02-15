import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('model/rf_model.pkl')

st.title("🏦 Loan Default Prediction App")

# Input fields
def get_user_input():
    Age = st.slider("Age", 18, 80, 30)
    Income = st.number_input("Income", min_value=0)
    LoanAmount = st.number_input("Loan Amount", min_value=0)
    CreditScore = st.slider("Credit Score", 300, 850, 650)
    MonthsEmployed = st.number_input("Months Employed", min_value=0)
    NumCreditLines = st.slider("Number of Credit Lines", 0, 20, 5)
    InterestRate = st.slider("Interest Rate (%)", 0.0, 50.0, 10.0)
    LoanTerm = st.number_input("Loan Term (months)", min_value=1)
    DTIRatio = st.slider("DTI Ratio", 0.0, 1.0, 0.3)

    Education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
    EmploymentType = st.selectbox("Employment Type", ["Salaried", "Self-employed", "Unemployed"])
    MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    HasMortgage = st.selectbox("Has Mortgage", ["Yes", "No"])
    HasDependents = st.selectbox("Has Dependents", ["Yes", "No"])
    LoanPurpose = st.selectbox("Loan Purpose", ["Home", "Car", "Education", "Business"])
    HasCoSigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

    data = {
        "Age": Age,
        "Income": Income,
        "LoanAmount": LoanAmount,
        "CreditScore": CreditScore,
        "MonthsEmployed": MonthsEmployed,
        "NumCreditLines": NumCreditLines,
        "InterestRate": InterestRate,
        "LoanTerm": LoanTerm,
        "DTIRatio": DTIRatio,
        "Education": Education,
        "EmploymentType": EmploymentType,
        "MaritalStatus": MaritalStatus,
        "HasMortgage": HasMortgage,
        "HasDependents": HasDependents,
        "LoanPurpose": LoanPurpose,
        "HasCoSigner": HasCoSigner
    }

    return pd.DataFrame([data])

# Collect input
input_df = get_user_input()

# Show Predict button
if st.button("Predict"):
    # Convert categorical values (temporary encoding)
    categorical_cols = ["Education", "EmploymentType", "MaritalStatus", "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner"]
    for col in categorical_cols:
        input_df[col] = pd.factorize(input_df[col])[0]

    # Make prediction
    prediction = model.predict(input_df)[0]

    # Display result
    st.subheader("Prediction")
    if prediction == 0:
        st.success("✅ Loan Likely to be Repaid")
    else:
        st.error("❌ High Risk of Default")
