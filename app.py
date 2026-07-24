import streamlit as st
import pickle

# Load Model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Category Mapping
category = {
    1: "🌍 World",
    2: "🏏 Sports",
    3: "💼 Business",
    4: "💻 Sci/Tech"
}

# Page Configuration
st.set_page_config(
    page_title="News Text Classification",
    page_icon="📰",
    layout="centered"
)

# Title
st.title("📰 News Text Classification")
st.write("Enter a news headline or article and predict its category.")

# Input Box
news = st.text_area(
    "Enter News Text",
    height=150,
    placeholder="Example: Apple launched a new AI-powered iPhone..."
)

# Predict Button
if st.button("Predict Category"):

    if news.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Convert text to TF-IDF
        vector = vectorizer.transform([news])

        # Prediction
        prediction = model.predict(vector)

        # Display Result
        st.success(f"Predicted Category: **{category[prediction[0]]}**")