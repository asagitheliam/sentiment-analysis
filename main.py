import pandas as pd
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

nltk.download('stopwords')
from nltk.corpus import stopwords

# -----------------------
# 1. DATASET (simple demo)
# -----------------------
data = {
    "text": [
        "I love this product, it is amazing",
        "This is the worst experience ever",
        "I am very happy with the service",
        "I hate this so much",
        "The movie was fantastic",
        "It was a terrible day",
        "Great quality and fast delivery",
        "Not good, very disappointed"
    ],
    "label": [1,0,1,0,1,0,1,0]  # 1 = positive, 0 = negative
}

df = pd.DataFrame(data)

# -----------------------
# 2. TEXT CLEANING
# -----------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["text"] = df["text"].apply(clean_text)

# -----------------------
# 3. TRAIN TEST SPLIT
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42
)

# -----------------------
# 4. TF-IDF FEATURE
# -----------------------
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------
# 5. MODEL (Logistic Regression)
# -----------------------
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# -----------------------
# 6. PREDICTION
# -----------------------
y_pred = model.predict(X_test_vec)

# -----------------------
# 7. EVALUATION METRICS
# -----------------------
print("=== Sentiment Analysis Results ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------
# 8. TEST NEW TEXT
# -----------------------
test_text = ["I really love this amazing experience"]
test_vec = vectorizer.transform(test_text)
print("\nPrediction (1=positive, 0=negative):", model.predict(test_vec))