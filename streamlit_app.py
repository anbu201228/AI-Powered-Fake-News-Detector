import streamlit as st
from src.data.preprocessor import TextPreprocessor
from src.models.classifier import FakeNewsClassifier

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("AI-Powered Fake News Detector")
st.write("Enter a news article below and the model will classify it as REAL or FAKE.")

text = st.text_area("News article text", height=250)
show_raw = st.checkbox("Show raw input text", value=True)
show_processed = st.checkbox("Show preprocessed text", value=True)
show_details = st.checkbox("Show detailed classification info", value=True)

if st.button("Detect"):
    if not text.strip():
        st.warning("Please enter some text to classify.")
    else:
        if show_raw:
            st.write("### Original article text")
            st.write(text)

        preprocessor = TextPreprocessor()
        classifier = FakeNewsClassifier()

        processed_text = preprocessor.preprocess_text(text)
        prediction, confidence, probabilities = classifier.predict(processed_text)

        label = "FAKE" if prediction == 1 else "REAL"
        st.subheader(f"Prediction: {label}")

        if show_details:
            st.write(f"- Confidence: {confidence:.2%}")
            st.write(f"- Probabilities: REAL={probabilities[0]:.2%}, FAKE={probabilities[1]:.2%}")
            st.write(f"- Label code: {prediction} ({'Fake' if prediction == 1 else 'Real'})")
            st.write(f"- Model: Logistic Regression with TF-IDF")

        if show_processed:
            st.write("---")
            st.write("### Processed text")
            st.write(processed_text)

        st.write("---")
        st.success("Detection complete. Scroll up for detailed information.")
