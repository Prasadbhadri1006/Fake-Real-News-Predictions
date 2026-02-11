import streamlit as st
import joblib
import re

# Load model & vectorizer
model = joblib.load("fake_real_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Clean function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Streamlit UI
st.set_page_config(page_title="Fake vs Real News Detector", page_icon="📰")

st.title("📰 Fake vs Real News Detector")
st.write("Paste any news text below and click Predict.")

news = st.text_area("Enter News Text", height=200)

if st.button("Predict"):
    if news.strip() == "":
        st.warning("Please enter some news text!")
    else:
        cleaned = clean_text(news)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        if prediction.lower() == "fake":
            st.error("❌ This news looks FAKE!")
        else:
            st.success("✅ This news looks REAL!")
