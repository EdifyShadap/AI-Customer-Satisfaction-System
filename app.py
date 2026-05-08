import streamlit as st
import pandas as pd
import joblib

# Load saved model
model = joblib.load("customer_satisfaction_model.pkl")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.info(
    "Machine Learning project using Random Forest Classifier "
    "for customer satisfaction prediction."
)

# Title
st.title("AI-Based Customer Satisfaction Prediction System")

st.subheader("Consumer Behavior Analytics using Machine Learning")

st.write(
    "This system predicts customer satisfaction levels "
    "based on purchasing behavior, spending patterns, "
    "ratings, and membership information."
)

# User Inputs
gender = st.selectbox("Gender", ["Male", "Female"])

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    step=1
)

city = st.number_input(
    "City Encoded Value",
    min_value=0,
    step=1
)

membership = st.selectbox(
    "Membership Type",
    ["Gold", "Silver", "Bronze"]
)

total_spend = st.number_input(
    "Total Spend",
    min_value=0,
    step=1
)

items_purchased = st.number_input(
    "Items Purchased",
    min_value=0,
    step=1
)

average_rating = st.slider(
    "Average Rating",
    1.0,
    5.0
)

discount = st.selectbox(
    "Discount Applied",
    ["Yes", "No"]
)

days = st.number_input(
    "Days Since Last Purchase",
    min_value=0,
    step=1
)

# Encoding Inputs
gender = 1 if gender == "Male" else 0

membership_mapping = {
    "Gold": 0,
    "Silver": 1,
    "Bronze": 2
}

membership = membership_mapping[membership]

discount = 1 if discount == "Yes" else 0

# Prediction Button
if st.button("Predict Satisfaction"):

    sample = pd.DataFrame([[
        gender,
        age,
        city,
        membership,
        total_spend,
        items_purchased,
        average_rating,
        discount,
        days
    ]], columns=[
        'Gender',
        'Age',
        'City',
        'Membership Type',
        'Total Spend',
        'Items Purchased',
        'Average Rating',
        'Discount Applied',
        'Days Since Last Purchase'
    ])

    prediction = model.predict(sample)

    labels = {
        0: "Neutral",
        1: "Satisfied",
        2: "Unsatisfied"
    }

    result = labels[prediction[0]]

    if result == "Satisfied":
        st.success(f"Predicted Satisfaction: {result}")

    elif result == "Neutral":
        st.warning(f"Predicted Satisfaction: {result}")

    else:
        st.error(f"Predicted Satisfaction: {result}")

# Footer
st.write("---")
st.write("Developed by Edi")