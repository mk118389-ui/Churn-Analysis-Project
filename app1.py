import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Churn Predictor", layout="centered")

st.title("🚀 AI Customer Churn Predictor")
st.markdown("---")

# ==============================
# LOAD MODEL FILES
# ==============================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ==============================
# INPUT SECTION (2 COLUMN UI)
# ==============================
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

with col2:
    monthlycharges = st.number_input(
        "Monthly Charges", 0.0, 10000.0, 50.0
    )
    payment = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Credit card", "Bank transfer"]
    )

# ==============================
# CREATE INPUT DATAFRAME
# ==============================
input_data = pd.DataFrame(columns=columns)
input_data.loc[0] = 0

# Fill numeric values safely
if 'tenure' in input_data.columns:
    input_data.at[0, 'tenure'] = tenure

if 'monthlycharges' in input_data.columns:
    input_data.at[0, 'monthlycharges'] = monthlycharges

# ==============================
# ENCODING (MATCH TRAINING)
# ==============================

# Contract encoding
if contract == "One year" and 'contract_one year' in input_data.columns:
    input_data.at[0, 'contract_one year'] = 1

elif contract == "Two year" and 'contract_two year' in input_data.columns:
    input_data.at[0, 'contract_two year'] = 1

# Payment encoding
if payment == "Electronic check" and 'paymentmethod_electronic check' in input_data.columns:
    input_data.at[0, 'paymentmethod_electronic check'] = 1

elif payment == "Mailed check" and 'paymentmethod_mailed check' in input_data.columns:
    input_data.at[0, 'paymentmethod_mailed check'] = 1

elif payment == "Credit card" and 'paymentmethod_credit card (automatic)' in input_data.columns:
    input_data.at[0, 'paymentmethod_credit card (automatic)'] = 1

# ==============================
# PREDICTION BUTTON
# ==============================
if st.button("🔍 Predict Churn"):

    try:
        # Scale input
        input_scaled = scaler.transform(input_data)

        # Predict probability
        prob = model.predict_proba(input_scaled)[0][1]

        # ==============================
        # OUTPUT
        # ==============================
        st.markdown("## 📊 Prediction Result")
        st.metric("Churn Probability", f"{prob:.2f}")

        # Risk classification
        if prob > 0.7:
            st.error("🔴 High Risk")
        elif prob > 0.4:
            st.warning("🟡 Medium Risk")
        else:
            st.success("🟢 Low Risk")

        # ==============================
        # INSIGHT
        # ==============================
        st.markdown("### 📌 Insight")

        if prob > 0.7:
            st.write("Customer is highly likely to churn. Immediate action required.")
        elif prob > 0.4:
            st.write("Customer shows moderate risk. Monitor engagement.")
        else:
            st.write("Customer is stable.")

        # ==============================
        # RECOMMENDATION
        # ==============================
        st.markdown("### 💡 Recommendation")

        if prob > 0.7:
            st.write("""
            - Offer discount  
            - Assign support agent  
            - Improve engagement  
            """)
        elif prob > 0.4:
            st.write("""
            - Send reminder  
            - Offer upgrade  
            """)
        else:
            st.write("""
            - Maintain service quality  
            """)

    except Exception as e:
        st.error("❌ Error in prediction")
        st.write(e)

# ==============================
# BULK PREDICTION SECTION
# ==============================
st.markdown("---")
st.markdown("## 📂 Bulk Prediction (Upload CSV)")

file = st.file_uploader("Upload Customer CSV")

if file:
    try:
        df = pd.read_csv(file)

        st.write("Preview of uploaded data:")
        st.dataframe(df.head())

        # Encode
        df_encoded = pd.get_dummies(df)

        # Match training columns
        df_encoded = df_encoded.reindex(columns=columns, fill_value=0)

        # Scale
        df_scaled = scaler.transform(df_encoded)

        # Predict
        df['churn_probability'] = model.predict_proba(df_scaled)[:, 1]

        # Risk classification
        df['risk'] = df['churn_probability'].apply(
            lambda x: 'High' if x > 0.7 else 'Medium' if x > 0.4 else 'Low'
        )

        st.markdown("### ✅ Prediction Results")
        st.dataframe(df.head())

        # Download button
        st.download_button(
            "⬇️ Download Results",
            df.to_csv(index=False),
            "churn_predictions.csv"
        )

    except Exception as e:
        st.error("Error processing file")
        st.write(e)