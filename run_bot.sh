#!/bin/bash
# Activate virtual environment if exists
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

# Ensure model is trained
if [ ! -f "models/fake_news_model.pkl" ]; then
  echo "Model not found, training model now..."
  python src/train.py
fi

echo "Running Fake News Detector CLI..."
read -p "Enter news text: " USERINPUT
python app.py -t "$USERINPUT"
