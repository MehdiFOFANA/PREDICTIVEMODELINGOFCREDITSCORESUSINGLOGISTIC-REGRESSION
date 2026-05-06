import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set Page Config
st.set_page_config(page_title="TCS Credit Risk Predictor", layout="centered", page_icon="🏦")

# --- LOAD ARTIFACTS ---
try:
    artifacts = joblib.load('credit_model_artifacts.pkl')
    model    = artifacts['model']
    scaler   = artifacts['scaler']
    features = artifacts['features']   # Full list of columns used during training
except FileNotFoundError:
    st.error("Model artifacts not found! Please ensure 'credit_model_artifacts.pkl' is in the directory.")
    st.stop()

# Numerical columns (must match Train_model.py exactly — scaler was fitted on these only)
NUMERICAL_COLS = [
    'duration', 'loan_amt', 'installment_rate',
    'present_residence_since', 'age',
    'num_curr_loans', 'num_people_provide_maint'
]

st.title("🏦 TCS Banking Credit Risk AI")
st.write("Predict applicant creditworthiness using Logistic Regression.")
st.markdown("---")

# ─────────────────────────────────────────────
# USER INPUT SECTION
# ─────────────────────────────────────────────
st.subheader("Applicant Financial Profile")

# ── Row 1: Loan basics ──────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    loan_amt = st.number_input("Loan Amount (DM)", 250, 18424, 2500)
with col2:
    duration = st.slider("Duration (Months)", 4, 72, 24)
with col3:
    installment_rate = st.slider("Installment Rate (% of income)", 1, 4, 2)

st.markdown("---")
st.subheader("Applicant Personal Details")

# ── Row 2: Personal info ─────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age", 18, 100, 30)
with col2:
    personal_stat_gender = st.selectbox(
        "Gender / Marital Status",
        ["female:divorced_or_married", "male:divorced",
         "male:married_or_widowed", "male:single"]
    )
with col3:
    present_residence_since = st.slider("Years at Current Address", 1, 4, 2)

# ── Row 3: Employment & Housing ──────────────
col1, col2, col3 = st.columns(3)
with col1:
    present_employment_since = st.selectbox(
        "Employment Duration",
        ["unemployed", "below_1y", "below_4y", "below_7y", "above_7y"]
    )
with col2:
    housing = st.selectbox("Housing", ["for_free", "own", "rent"])
with col3:
    job = st.selectbox(
        "Job Type",
        ["management_or_self_emp", "skilled_official",
         "unemployed_non_resident", "unskilled_resident"]
    )

st.markdown("---")
st.subheader("Financial History")

# ── Row 4: Accounts ──────────────────────────
col1, col2 = st.columns(2)
with col1:
    checking_acc_status = st.selectbox(
        "Checking Account Balance",
        ["above:200", "below_0", "below_200", "no_cheking_acc"]
    )
with col2:
    saving_acc_bonds = st.selectbox(
        "Savings Account Balance",
        ["above_1000", "below_100", "below_500", "below_1000",
         "unknown_no_saving_acc"]
    )

# ── Row 5: Credit history ────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    cred_hist = st.selectbox(
        "Credit History",
        ["curr_loans_paid_duly", "delay_in_past",
         "no_loan_or_paid_duly_other", "paid_duly_this_bank",
         "risky_acc_or_curr_loan_other"]
    )
with col2:
    other_installment_plans = st.selectbox(
        "Other Installment Plans", ["bank", "none", "store"]
    )
with col3:
    num_curr_loans = st.slider("Number of Existing Loans", 1, 4, 1)

st.markdown("---")
st.subheader("Loan Purpose & Guarantors")

# ── Row 6: Purpose & collateral ─────────────
col1, col2 = st.columns(2)
with col1:
    purpose = st.selectbox(
        "Loan Purpose",
        ["business", "car_new", "car_used", "domestic_applience",
         "education", "furniture_equipment", "others",
         "radio_tv", "repairs", "retraining"]
    )
with col2:
    property_type = st.selectbox(
        "Property / Collateral",
        ["car_or_other", "life_insurance_or_aggreements",
         "real_estate", "unknown_or_no_property"]
    )

col1, col2 = st.columns(2)
with col1:
    other_debtors_guarantors = st.selectbox(
        "Other Debtors / Guarantors", ["co_applicant", "guarantor", "none"]
    )
with col2:
    num_people_provide_maint = st.slider("Dependants", 1, 2, 1)

col1, col2 = st.columns(2)
with col1:
    telephone = st.selectbox("Telephone Registered?", ["no", "yes"])
with col2:
    is_foreign_worker = st.selectbox("Foreign Worker?", ["no", "yes"])

# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
st.markdown("---")
if st.button("🔍 Calculate Credit Risk", use_container_width=True):

    # 1. Build a zero-filled DataFrame with every training feature
    input_df = pd.DataFrame(0, index=[0], columns=features)

    # 2. Fill numerical columns
    input_df['loan_amt']                  = loan_amt
    input_df['duration']                  = duration
    input_df['installment_rate']          = installment_rate
    input_df['present_residence_since']   = present_residence_since
    input_df['age']                       = age
    input_df['num_curr_loans']            = num_curr_loans
    input_df['num_people_provide_maint']  = num_people_provide_maint

    # 3. Set one-hot columns for each categorical variable
    #    (the baseline category for each group stays at 0 — that is correct)
    def set_dummies(prefix, value):
        col = f"{prefix}_{value}"
        if col in input_df.columns:
            input_df[col] = 1

    set_dummies("checking_acc_status",       checking_acc_status)
    set_dummies("cred_hist",                 cred_hist)
    set_dummies("purpose",                   purpose)
    set_dummies("saving_acc_bonds",          saving_acc_bonds)
    set_dummies("present_employment_since",  present_employment_since)
    set_dummies("personal_stat_gender",      personal_stat_gender)
    set_dummies("other_debtors_guarantors",  other_debtors_guarantors)
    set_dummies("property",                  property_type)
    set_dummies("other_installment_plans",   other_installment_plans)
    set_dummies("housing",                   housing)
    set_dummies("job",                       job)
    set_dummies("telephone",                 telephone)
    set_dummies("is_foreign_worker",         is_foreign_worker)

    try:
        # 4. Ensure column order matches training
        input_df = input_df[features]

        # 5. BUG FIX: Scale ONLY numerical columns — the scaler was fitted on
        #    these 7 columns only (not the entire feature set).
        input_df[NUMERICAL_COLS] = scaler.transform(input_df[NUMERICAL_COLS])

        # 6. Predict
        prob_good = model.predict_proba(input_df)[0][1]   # P(class=good)

        # 7. Display
        st.markdown("### Prediction Result")
        if prob_good >= 0.5:
            st.success("✅ **APPROVED — Good Credit Risk**")
            st.metric("Confidence (Creditworthy)", f"{prob_good:.1%}")
            st.balloons()
        else:
            st.error("❌ **REJECTED — High Credit Risk**")
            st.metric("Probability of Default", f"{1 - prob_good:.1%}")

    except Exception as e:
        st.error(f"Prediction error: {e}")