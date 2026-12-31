import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "data" / "emails.csv"

data = pd.read_csv(csv_path)

# Display the first five emails
print("\n--- FIRST FIVE EMAILS ---")
print(data.head())

# Get the number of rows and columns
print("\n--- DATASET SIZE ---")
print(data.shape)

# Count spam and legitimate emails
print("\n--- EMAIL CATEGORIES ---")
print(data["label"].value_counts())

# Check for missing values
print("\n--- MISSING VALUES ---")
print(data.isnull().sum())

from sklearn.feature_extraction.text import TfidfVectorizer

# Create our TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert email messages into numerical values
email_vectors = vectorizer.fit_transform(data["message"])

# Display the words learned by the vectorizer
print("\n--- WORDS LEARNED ---")
print(vectorizer.get_feature_names_out())

# Display the shape of our numerical data
print("\n--- VECTORIZED DATA SIZE ---")
print(email_vectors.shape)

# Examine the numerical representation of the first email
print("\n--- FIRST EMAIL NUMERICAL VALUES ---")

first_email = email_vectors[0].toarray()[0]

for word, score in zip(vectorizer.get_feature_names_out(), first_email):
    if score > 0:
        print(f"{word}: {score:.3f}")

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Separate email messages and their labels
X = data["message"]
y = data["label"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create our AI model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("\n--- MODEL ACCURACY ---")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, predictions, zero_division=0))

# Interactive spam detection

print("\n===== AI SPAM DETECTOR =====")

while True:

    email_text = input("\nEnter an email (or type 'quit' to exit): ")

    # Check if the user wants to exit
    if email_text.lower() == "quit":
        print("Thank you for using the spam detector!")
        break

    # Check for empty input
    if not email_text.strip():
        print("Please enter an email message.")
        continue

    # Predict the email category
    prediction = model.predict([email_text])[0]

    print("\n--- RESULT ---")
    print("Email:", email_text)
    print("Classification:", prediction.upper())