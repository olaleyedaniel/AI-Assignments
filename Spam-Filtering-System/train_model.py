import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Locate project folders
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "spamassassin_emails.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "spam_classifier.joblib"


# 1. Load dataset
data = pd.read_csv(DATA_PATH)

print("\n--- ORIGINAL DATASET ---")
print("Total emails:", len(data))


# 2. Clean the dataset
data = data.dropna(subset=["label", "message"])

data["label"] = data["label"].str.strip().str.lower()
data["message"] = data["message"].astype(str).str.strip()

data = data[data["message"] != ""]

# Remove duplicate messages
before = len(data)

data = data.drop_duplicates(
    subset=["message"]
).reset_index(drop=True)

duplicates_removed = before - len(data)


print("\n--- CLEANING RESULTS ---")
print("Duplicates removed:", duplicates_removed)
print("Emails remaining:", len(data))

print("\nEmail categories:")
print(data["label"].value_counts())


# 3. Separate messages and labels
X = data["message"]
y = data["label"]


# 4. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n--- DATA SPLIT ---")
print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))


# 5. Create our machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])


# 6. Calculate balanced sample weights
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# Train our AI model using balanced weights
print("\nTraining AI model with balanced weights...")

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

print("Training completed!")


# 7. Test the model
predictions = model.predict(X_test)


# 8. Evaluate performance
accuracy = accuracy_score(y_test, predictions)

print("\n--- MODEL ACCURACY ---")
print(f"{accuracy * 100:.2f}%")


print("\n--- CLASSIFICATION REPORT ---")

print(
    classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        zero_division=0
    )
)


# 9. Display confusion matrix
print("\n--- CONFUSION MATRIX ---")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["ham", "spam"]
    )
)


# 10. Save the trained model
joblib.dump(model, MODEL_PATH)

print("\n--- MODEL SAVED ---")
print(MODEL_PATH)