# AI-Powered Fake News Detector

A machine learning project that detects fake news using natural language processing and classification algorithms.

## 🚀 Features

- 🤖 **Text Preprocessing:** Tokenization, stopword removal, and lemmatization
- 🔄 **Feature Extraction:** TF-IDF vectorization for text representation
- 🧠 **Classification Model:** Logistic Regression for fake/real news detection
- 📊 **Model Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrix
- 🌐 **Web Interface:** Streamlit app for easy news analysis

## 📂 Project Structure

```
.
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── src/
│   ├── data/
│   │   └── preprocessor.py     # Text preprocessing utilities
│   ├── models/
│   │   └── classifier.py       # ML model and prediction logic
│   └── train.py                # Model training script
├── data/                       # Dataset storage
├── models/                     # Trained models and vectorizers
└── README.md                   # Project documentation
```

## 🛠️ Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python src/train.py
```

### 3. Run the CLI Detector
```bash
python app.py -t "Your news article text here"
```

Or run interactively:
```bash
python app.py
```
Then paste your article text and press Enter.

## 📊 Model Performance

The model achieves high accuracy in detecting fake news through:
- Text preprocessing with NLP techniques
- TF-IDF feature extraction
- Logistic Regression classification
- Comprehensive evaluation metrics

## 🔧 Usage

1. **Training:** Run `src/train.py` to train the model on sample data
2. **CLI Detector:** Run `app.py` for command-line predictions
3. **Prediction:** Enter news text and get instant fake/real classification

## 📈 Project Plan

This project follows a 5-step development plan:
1. ✅ Collect and preprocess labeled dataset using NLP techniques
2. ✅ Convert text into numerical features using TF-IDF
3. ✅ Train classification model (Logistic Regression)
4. ✅ Evaluate performance with accuracy, precision, recall metrics
5. ✅ Deploy web app (Streamlit) for user predictions

## 📄 License

MIT License
