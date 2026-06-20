import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

df = pd.read_csv('dataset/spam.csv', sep='\t', header=None, names=['label', 'message'])
X = df['message']
y = df['label']

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_vec = vectorizer.fit_transform(X)

test_msg = ["Wow this site is legit , i just won a new iphone"]
test_vec = vectorizer.transform(test_msg)

print("Testing models on:", test_msg[0])

# NB
nb = MultinomialNB()
nb.fit(X_vec, y)
print("Naive Bayes:", nb.predict(test_vec)[0])

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_vec, y)
print("Logistic Regression:", lr.predict(test_vec)[0])

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_vec, y)
print("Random Forest:", rf.predict(test_vec)[0])

# SVC
svc = SVC(probability=True)
svc.fit(X_vec, y)
print("SVC:", svc.predict(test_vec)[0])
