import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load('best_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')

# Page configuration
st.set_page_config(
    page_title="News Sentiment Analysis",
    page_icon="📰"
)

# Application title
st.title("📰 News Sentiment Analysis")

st.write(
    "Enter a news title and description "
    "to analyze its sentiment."
)

# User inputs
title = st.text_input("News Title")

description = st.text_area("News Description")

# Analyze button
if st.button("Analyze Sentiment"):

    if title.strip() and description.strip():

        text = title + " " + description

        text_vectorized = tfidf.transform([text])

       # prediction = model.predict(text_vectorized)[0]
        # prediction = str(model.predict(text_vectorized)[0]).strip().lower()

        # st.write("Prediction:", prediction)
        # st.write("Model Classes:", model.classes_)

        # st.subheader("Analysis Result")

        # if prediction == "positive":
        #     st.success("Positive 😊")

        # elif prediction == "negative":
        #     st.error("Negative 😟")

        # else:
        #     st.info("Neutral 😐")


        prediction = str(model.predict(text_vectorized)[0]).strip().lower()

        st.write("Prediction:", prediction)
        st.write("Model Classes:", model.classes_)

        st.subheader("Analysis Result")

        if prediction == "positive":
            st.success("Positive 😊")

        elif prediction == "negative":
            st.error("Negative 😟")

        else:
            st.info("Neutral 😐")

    else:
        st.warning("Please enter both title and description.")