import streamlit as st
import numpy as np
import joblib as jb


model = jb.load("models/diabetes_model.pkl")
scaler = jb.load("models/scaler.pkl")

st.set_page_config(
    page_title="AI Diabetes Prediction",

    page_icon="🩺",

    layout="centered"
)

st.title("🩺 AI Diabetes Prediction")
st.write("Enter the patient's medical details below.")

preg = st.number_input("Pregnancies", 0, 20, 1)

glu = st.number_input("Glucose", 0, 300, 120)

bp = st.number_input("Blood Pressure", 0, 200, 70)

skin = st.number_input("Skin Thickness", 0, 100, 20)

insulin = st.number_input("Insulin", 0, 900, 80)

bmi = st.number_input("BMI", 0.0, 70.0, 25.0)

dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)

age = st.number_input("Age", 1, 120, 30)

if st.button("Predict"):

    data = np.array([[preg,
                      glu,
                      bp,
                      skin,
                      insulin,
                      bmi,
                      dpf,
                      age]])

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)[0]

    probability = model.predict_proba(scaled)[0]

    st.divider()

    if prediction == 1:


        st.error("⚠️ High Risk of Diabetes")

    else:
        
        st.success("✅ Low Risk of Diabetes")

    st.subheader("Prediction Probability")

    st.write(f"Non-Diabetic : **{probability[0]*100:.2f}%**")

    st.write(f"Diabetic : **{probability[1]*100:.2f}%**")

    st.progress(float(probability[1]))