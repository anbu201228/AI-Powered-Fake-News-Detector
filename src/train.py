import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.data.preprocessor import TextPreprocessor
from src.models.classifier import FakeNewsClassifier

def load_data(filepath):
    """Load and prepare the dataset."""
    # For demo purposes, create a sample dataset
    # In real scenario, load from CSV file
    data = {
        'text': [
            "Breaking news: Scientists discover new planet with life",
            "Local man wins lottery for the third time this year",
            "Government announces new tax policy affecting millions",
            "Celebrity caught in major scandal involving drugs",
            "Stock market crashes due to unexpected economic news",
            "New study shows benefits of healthy eating habits",
            "Politician makes controversial statement about climate change",
            "Sports team wins championship in dramatic fashion",
            "Technology company releases groundbreaking new product",
            "Weather forecast predicts heavy rain for the weekend",
            "This is obviously fake news about aliens landing",
            "Unbelievable story about time travel invention",
            "Conspiracy theory about secret government operations",
            "Fake article about miracle cure for all diseases",
            "Ridiculous claim about flat earth theory being proven"
        ],
        'label': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]  # 0 = real, 1 = fake
    }

    df = pd.DataFrame(data)
    return df

def evaluate_model(y_true, y_pred):
    """Evaluate model performance."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Model Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('models/confusion_matrix.png')
    plt.show()

    return accuracy, precision, recall, f1

def main():
    # Load data
    print("Loading data...")
    df = load_data('data/fake_news_dataset.csv')  # This file doesn't exist, using sample data

    # Preprocess text
    print("Preprocessing text...")
    preprocessor = TextPreprocessor()
    df['processed_text'] = preprocessor.preprocess_batch(df['text'].tolist())

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )

    # Train model
    print("Training model...")
    model, vectorizer = FakeNewsClassifier.train_and_save_model(
        X_train.tolist(), y_train.tolist()
    )

    # Evaluate model
    print("Evaluating model...")
    X_test_vectorized = vectorizer.transform(X_test.tolist())
    y_pred = model.predict(X_test_vectorized)

    evaluate_model(y_test.tolist(), y_pred)

    print("Training completed!")

if __name__ == "__main__":
    main()