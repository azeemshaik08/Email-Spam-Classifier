import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# Load Dataset
# ----------------------------
try:
    data = pd.read_csv("spam.csv", encoding="latin-1")
except FileNotFoundError:
    print("Error: spam.csv file not found!")
    exit()

# Keep required columns
data = data[['label', 'message']]

# Convert labels
data['label'] = data['label'].map({
    'ham': 0,
    'spam': 1
})

# Remove missing values
data = data.dropna()

# Features and Labels
X = data['message']
y = data['label']

# ----------------------------
# Split Dataset
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ----------------------------
# Convert Text to Features
# ----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ----------------------------
# Train Model
# ----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ----------------------------
# Test Accuracy
# ----------------------------
y_pred = model.predict(X_test)

print("=" * 50)
print("Email Spam Classifier")
print("=" * 50)

print("\nAccuracy : {:.2f}%".format(
    accuracy_score(y_test, y_pred) * 100
))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("=" * 50)

# ----------------------------
# Predict User Input
# ----------------------------
while True:

    email = input("\nEnter Email Text (type 'exit' to quit): ")

    if email.lower() == "exit":
        print("Program Closed.")
        break

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    probability = model.predict_proba(email_vector)

    ham_prob = probability[0][0] * 100
    spam_prob = probability[0][1] * 100

    print("\nPrediction Probabilities")
    print("------------------------")
    print(f"HAM  : {ham_prob:.2f}%")
    print(f"SPAM : {spam_prob:.2f}%")

    print("------------------------")

    if prediction[0] == 1:
        print("RESULT : SPAM EMAIL")
    else:
        print("RESULT : NOT SPAM EMAIL")

    print("=" * 50)