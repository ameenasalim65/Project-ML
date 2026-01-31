import streamlit as st
import numpy as np
import joblib

# ================= LOAD MODELS =================
admission_model = joblib.load("admission_model.pkl")
scholarship_model = joblib.load("scholarship_model.pkl")
budget_model = joblib.load("budget_model.pkl")

st.title("🎓International University Selection System")

# ================= USER INPUT =================
student_gpa = st.slider("Student GPA", 0.0, 10.0, 7.0)
total_budget = st.number_input("Total Budget", 100000, 10000000, 500000)

course = st.selectbox("Preferred Course", [
    'BBA','BCom','Biomedical Engineering','Business Analytics',
    'Computer Science','Cyber Security','Data Science',
    'Information Technology','MBA','MCom','Medicine',
    'Nursing','Public Health'
])

country = st.selectbox("Preferred Country", [
    'Canada','China','France','Germany','Italy','Malta',
    'Netherlands','Poland','South Korea','Sweden',
    'Switzerland','UAE','UK'
])

# ================= PREDICTION =================
if st.button("Predict"):

    x_input = {
        'student_gpa': student_gpa,
        'total_budget': total_budget,

        # Course columns
        'preferred_course_BBA': 0,
        'preferred_course_BCom': 0,
        'preferred_course_Biomedical Engineering': 0,
        'preferred_course_Business Analytics': 0,
        'preferred_course_Computer Science': 0,
        'preferred_course_Cyber Security': 0,
        'preferred_course_Data Science': 0,
        'preferred_course_Information Technology': 0,
        'preferred_course_MBA': 0,
        'preferred_course_MCom': 0,
        'preferred_course_Medicine': 0,
        'preferred_course_Nursing': 0,
        'preferred_course_Public Health': 0,

        # Country columns
        'preferred_country_Canada': 0,
        'preferred_country_China': 0,
        'preferred_country_France': 0,
        'preferred_country_Germany': 0,
        'preferred_country_Italy': 0,
        'preferred_country_Malta': 0,
        'preferred_country_Netherlands': 0,
        'preferred_country_Poland': 0,
        'preferred_country_South Korea': 0,
        'preferred_country_Sweden': 0,
        'preferred_country_Switzerland': 0,
        'preferred_country_UAE': 0,
        'preferred_country_UK': 0,
    }

    # Set selected values to 1
    x_input[f'preferred_course_{course}'] = 1
    x_input[f'preferred_country_{country}'] = 1

    x_input = np.array([list(x_input.values())])

    # Predictions
    admission_pred = admission_model.predict(x_input)[0]
    scholarship_pred = scholarship_model.predict(x_input)[0]
    budget_pred = budget_model.predict(x_input)[0]

    # Output
    st.subheader("🎯 Prediction Results")

    st.write("Admission Chance:",
             "✅ High" if admission_pred == 1 else "❌ Low")

    st.write("Scholarship Chance:",
             "🎉 Yes" if scholarship_pred == 1 else "No")

    st.write(f"Estimated Remaining Budget: ₹{int(budget_pred):,}")
