import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Title
st.title("🏠 House Price Prediction App")

st.write("This app predicts house prices using a simple ML model.")

# Create sample dataset
data = pd.DataFrame({
    "size_sqft": [500, 800, 1000, 1200, 1500, 1800, 2000],
    "price": [100000, 160000, 200000, 240000, 300000, 360000, 400000]
})

# Train ML model
X = data[["size_sqft"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

# User input
st.subheader("Enter House Size")
size = st.slider("Size (in square feet)", 400, 2500, 1000)

# Prediction
prediction = model.predict([[size]])

# Output
st.subheader("Predicted Price")
st.success(f"${prediction[0]:,.0f}")

# Show data
st.subheader("Training Data")
st.dataframe(data)


