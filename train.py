import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset (TSV format without header row: 'label' tab 'message')
print("Loading dataset...")
df = pd.read_csv('dataset/spam.csv', sep='\t', header=None, names=['label', 'message'])

# Split dataset into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

# Convert text documents to a matrix of TF-IDF features. 
# Remove common English stop words and limit vocabulary size to 5,000 features.
print("Vectorizing & training Multinomial Naive Bayes...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)

# Initialize and fit the Multinomial Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluate the model on the test dataset
y_pred = model.predict(vectorizer.transform(X_test))
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))

# Serialize and save both the model and the vectorizer for inference in app.py
print("Saving model and vectorizer...")
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
