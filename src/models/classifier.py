import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

class FakeNewsClassifier:
    def __init__(self, model_path='models/fake_news_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        self.load_model()

    def load_model(self):
        """Load the trained model and vectorizer."""
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
        except FileNotFoundError:
            print("Model files not found. Please train the model first.")
            self.model = None
            self.vectorizer = None

    def predict(self, text):
        """
        Predict if the text is fake or real news.

        Returns:
            prediction (int): 1 for fake, 0 for real
            confidence (float): confidence score
            probabilities (array): probability for each class
        """
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please train the model first.")

        # Vectorize the text
        text_vectorized = self.vectorizer.transform([text])

        # Get prediction and probabilities
        prediction = self.model.predict(text_vectorized)[0]
        probabilities = self.model.predict_proba(text_vectorized)[0]
        confidence = max(probabilities)

        return prediction, confidence, probabilities

    @staticmethod
    def train_and_save_model(X_train, y_train, model_path='models/fake_news_model.pkl', vectorizer_path='models/tfidf_vectorizer.pkl'):
        """Train and save the model."""
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vectorized = vectorizer.fit_transform(X_train)

        # Train logistic regression model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_vectorized, y_train)

        # Save model and vectorizer
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        joblib.dump(vectorizer, vectorizer_path)

        print(f"Model saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")

        return model, vectorizer