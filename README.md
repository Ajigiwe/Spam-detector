# 🛡️ Spam Text Classifier — Mid-Semester AI Project

## Project Overview

Build a lightweight machine learning model that predicts whether a text message is **Spam or Safe (Ham)** based on its text content. The model is trained on a real-world dataset using Python and scikit-learn, and exposed through a premium, interactive web interface.

This project demonstrates a complete NLP (Natural Language Processing) pipeline: data loading → text vectorization (TF-IDF) → model training (Naive Bayes) → data augmentation → deployment-ready prediction.

---

## Learning Objectives

By completing this project, you will be able to:

- Load and explore a real-world text dataset using pandas
- Preprocess and vectorize raw text data using TF-IDF
- Train a classification model using scikit-learn
- Evaluate model performance using precision, recall, and accuracy
- Augment training data to solve adversarial edge cases (Modern Threat Intelligence)
- Save and reload a trained model for inference
- Build a premium Flask web application with a dynamic frontend

---

## Dataset

**Name:** SMS Spam Collection Dataset
**Source:** UCI Machine Learning Repository
**URL:** https://archive.ics.uci.edu/ml/datasets/sms+spam+collection
**File to use:** `spam.csv` (Tab-separated values)

**Size:** ~5,574 rows, 2 columns (augmented to ~6,000 rows)

**Key Features:**

| Feature | Description |
|---|---|
| `label` | The target label: "spam" or "ham" |
| `message` | The raw text content of the SMS message |

**Target Variable:** 
- `ham` = Safe Message
- `spam` = Unsolicited / Scam Message

---

## Project Structure

```
spam-classifier/
│
├── dataset/
│   └── spam.csv                 # Raw dataset (tab-separated)
│
├── templates/
│   └── index.html               # Premium frontend UI
│
├── download_data.py             # Script to download the dataset
├── generate_modern_spam.py      # Data augmentation script
├── train.py                     # Full training pipeline
├── app.py                       # Flask web server
├── model.pkl                    # Saved trained model
├── vectorizer.pkl               # Saved TF-IDF vocabulary
├── confusion_matrix.png         # Evaluation visualization
└── README.md                    # This file
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| pandas | Data loading and manipulation |
| scikit-learn | TF-IDF vectorization, model training, evaluation |
| joblib | Saving and loading the trained model and vectorizer |
| matplotlib / seaborn | Visualizations (confusion matrix) |
| Flask | Backend API and web server |
| HTML / CSS / JS | Premium interactive UI |

---

## Step-by-Step Implementation

### Step 1 — Download the Dataset

Run the download script to automatically fetch the data:

```bash
python download_data.py
```

---

### Step 2 — Augment the Data (Teachable Moment)

The original 2011 dataset doesn't know modern slang (like "this site is legit"). We inject custom modern spam into the dataset to make it robust against adversarial attacks:

```bash
python generate_modern_spam.py
```

---

### Step 3 — Train the Model

In `train.py`, we load the data, vectorize it, and train a Multinomial Naive Bayes model:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load data
df = pd.read_csv('dataset/spam.csv', sep='\t', header=None, names=['label', 'message'])

# Split
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

# Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))

# Save
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
```

Run the training pipeline:
```bash
python train.py
```

---

### Step 4 — Run the Web App (`app.py`)

Start the Flask backend:

```bash
python app.py
```
Open your browser to `http://localhost:5000`.

---

## Expected Results

| Metric | Expected Value |
|---|---|
| Accuracy | ~98.2% |
| Precision (Spam) | 100% |
| Recall (Spam) | ~92% |
| Training time | < 2 seconds |
| Model file size | < 1 MB |

---

## Project Deliverables

- [x] `download_data.py` — script to fetch the UCI dataset
- [x] `generate_modern_spam.py` — script for data augmentation
- [x] `train.py` — full training pipeline with evaluation
- [x] `model.pkl` & `vectorizer.pkl` — saved AI files
- [x] `confusion_matrix.png` — evaluation visualization
- [x] `app.py` & `index.html` — Fully functional premium web app
- [ ] Report/slides explaining your pipeline and results

---

## Key Concepts to Explain in Your Report

1. **TF-IDF Vectorization** — How we turn raw English text into mathematical numbers based on word frequency.
2. **Naive Bayes** — A probability-based algorithm perfectly suited for "bag-of-words" classification.
3. **Data Augmentation** — How we solved the "adversarial slang" problem by manually injecting modern spam into the dataset.
4. **Precision vs Recall** — Why 100% Precision is critical for a spam filter (guaranteeing we never accidentally delete a safe message).
5. **Confusion Matrix** — How to visually prove the model's accuracy.

---

## Common Pitfalls to Avoid

- **Forgetting to vectorizer.transform()**: You must apply the exact same vectorizer to your test data (and incoming web requests) that you `fit` on your training data.
- **Not saving the vectorizer**: The web app needs both the model AND the vectorizer to function.
- **Restarting the Server**: If you retrain the model (`python train.py`), you must restart the Flask server for it to load the new `.pkl` files into memory!

---

## References

- UCI ML Repository — SMS Spam Collection Dataset: https://archive.ics.uci.edu/ml/datasets/sms+spam+collection
- scikit-learn Documentation: https://scikit-learn.org/stable/
- Flask Documentation: https://flask.palletsprojects.com/
