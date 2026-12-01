import streamlit as st
import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Fake News Detection", page_icon=":newspaper:", layout="centered")
st.markdown("""
<style>
.stApp {
    background-color: #f0f7ff;
}
h1 {
    color: #174ea6;
    text-align: center;    
}
.stButton > button {
    background-color: #174ea6;
    color: white;
    border: none;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)
st.title("Fake News Detection System")
st.write("Check whether a news headline or text looks REAL or FAKE.")
st.markdown("---")
news = st.text_area(
    "Enter News Here:",
    placeholder="Paste your news text here..."
)
if st.button("Check News"):
    if news.strip():
        news_vector = vectorizer.transform([news])
        prediction = model.predict(news_vector)
        if prediction[0] == "FAKE":
            
        
            st.error(f"Prediction: {prediction[0]}")
        else:
            st.success(f"Prediction: {prediction[0]}")
    else:
        st.warning("Please enter some news first.")
st.markdown("---")
st.subheader("About Our Project")
st.write(""" 
Fake News Detection System uses Machine Learning to predict whether new is Fake or Real.""")
st.write("Technologies Used: Python, Machine Learning, Streamlit")
st.write("Created By: Khushboo Kumari")