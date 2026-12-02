import streamlit as st
from predict import predict

st.title("Iris predictor")
st.subheader("Enter measurements (in cm)")
st.text("[For checking] usual values for setosa: 5, 3.7, 1.3, 0.2")
st.text("for versicolor: 6.3, 2.9, 5, 1.4")
st.text("for virginica: 6.5, 2.6, 5.5, 2.1")

sepal_length = st.number_input("Sepal length", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length", min_value=0.0, max_value=10.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: **{species}**")