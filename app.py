import sys
import os
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.preprocessor import TextPreprocessor
from src.models.classifier import FakeNewsClassifier


def load_preprocessor():
    return TextPreprocessor()


def load_classifier():
    return FakeNewsClassifier()


def main():
    parser = argparse.ArgumentParser(description='AI-Powered Fake News Detector (CLI)')
    parser.add_argument('-t', '--text', type=str, default=None, help='News text to classify')
    args = parser.parse_args()

    if args.text is None:
        print('Enter the news article text (single line) and press Enter:')
        args.text = sys.stdin.read().strip()

    if not args.text:
        print('No text provided. Exiting.')
        sys.exit(1)

    preprocessor = load_preprocessor()
    classifier = load_classifier()

    processed_text = preprocessor.preprocess_text(args.text)
    prediction, confidence, probabilities = classifier.predict(processed_text)

    label = 'FAKE' if prediction == 1 else 'REAL'
    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Probabilities: REAL={probabilities[0]:.2%}, FAKE={probabilities[1]:.2%}")
    print(f"Processed text: {processed_text}\n")


if __name__ == '__main__':
    main()