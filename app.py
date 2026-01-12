# app.py
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

st.title("🫀 Heart Disease Prediction")
st.write("Enter patient health details to predict risk of heart disease")

# -------- Load trained Decision Tree model --------
model = pickle.load(open("model.pkl", "rb"))

# Extract trained feature names from the model
# DecisionTreeClassifier stores feature names in tree_.feature indices, but safest: we define manually
# (Since columns.pkl nahi hai, define feature names explicitly)
feature_names = [
    "age","sex","cp","trestbps","chol","fbs","restecg",
    "thalach","exang","oldpeak","slope","ca","thal"
]

# -------- User Input Form --------
st.subheader("Patient Details")

age = st.number_input("Age", min_value=0, max_value=120, step=1)
sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure (mmHg)", min_value=0)
chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
restecg = st.selectbox("Rest ECG (0-2)", [0,1,2])
thalach = st.number_input("Max Heart Rate Achieved", min_value=0)
exang = st.selectbox("Exercise Induced Angina (0=No,1=Yes)", [0,1])
oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, step=0.1)
slope = st.selectbox("Slope of ST Segment (0-2)", [0,1,2])
ca = st.selectbox("Number of Major Vessels (0-3)", [0,1,2,3])
thal = st.selectbox("Thalassemia (1=Normal,2=Fixed defect,3=Reversible defect)", [1,2,3])

# -------- Prediction --------
if st.button("Predict Heart Disease Risk"):
    input_dict = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    input_df = pd.DataFrame([input_dict])

    # Align columns dynamically (manual order)
    input_df = input_df[feature_names]

    # Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # probability of disease

    if prediction == 1:
        st.error(f"⚠️ Risk Detected! Probability: {probability:.2f}")
    else:
        st.success(f"✅ No Heart Disease Risk. Probability: {probability:.2f}")
