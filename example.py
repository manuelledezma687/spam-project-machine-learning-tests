import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# === DATA PREPARATION PHASE (loading and preparing testable input data) ===
df = pd.read_csv("spam.csv")

# Extract input texts (X) and labels (y)
X = df['message']
y = df['label']

# Inspect basic dataset structure and distribution
print(df.head())
print(f"\nTotal messages: {len(df)}")
print(f"Class distribution:\n{df['label'].value_counts()}")

# Split dataset into training (80%) and testing (20%)
# Ensures the model is evaluated on unseen messages
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert raw text into numerical token counts using Bag-of-Words
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)   # Learn vocabulary + transform training data
X_test_counts = vectorizer.transform(X_test)         # Only transform test data (no fit here)



# === TRAINING PHASE (model learns patterns from labeled examples) ===
model = MultinomialNB()
model.fit(X_train_counts, y_train)   # Train Naive Bayes classifier on vectorized messages

# === TESTING PHASE (evaluate performance on unseen data) ===
y_pred = model.predict(X_test_counts)



# === METRIC EVALUATION (quantify model quality) ===
# Accuracy: overall correctness of predictions
# Precision: how reliable spam predictions are (low FP)
# Recall: how many real spam messages the model catches (low FN)
# F1: harmonic mean between precision and recall
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label='spam'))
print("Recall:", recall_score(y_test, y_pred, pos_label='spam'))
print("F1 Score:", f1_score(y_test, y_pred, pos_label='spam'))

# Detailed performance breakdown per class
print("\nClassification report:\n", classification_report(y_test, y_pred))



# === MANUAL TESTING WITH NEW MESSAGES (sanity checks) ===
test_messages = [
    "Congratulations! You won a free iPhone. Click here!",
    "Hey, are we still meeting for coffee tomorrow?"
]

# Transform custom messages using the same vectorizer as training
test_vectorized = vectorizer.transform(test_messages)
predictions = model.predict(test_vectorized)

# Display predicted labels for each custom message
for msg, pred in zip(test_messages, predictions):
    print(f"\n'{msg}'\n→ Prediction: {pred}")
