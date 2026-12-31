import pandas as pd
from pathlib import Path

# Locate our project folder
BASE_DIR = Path(__file__).resolve().parent

# Load our larger dataset
CSV_PATH = BASE_DIR / "data" / "spamassassin_emails.csv"

data = pd.read_csv(CSV_PATH)

# Display dataset information
print("\n--- DATASET INFORMATION ---")
print(data.info())

# Display dataset size
print("\n--- DATASET SIZE ---")
print(data.shape)

# Count email categories
print("\n--- EMAIL CATEGORIES ---")
print(data["label"].value_counts())

# Check missing values
print("\n--- MISSING VALUES ---")
print(data.isnull().sum())

# Check duplicate emails
print("\n--- DUPLICATE EMAILS ---")
print(data["message"].duplicated().sum())

# Check empty messages
print("\n--- EMPTY EMAILS ---")
print(data["message"].fillna("").str.strip().eq("").sum())

# Display sample emails
print("\n--- SAMPLE EMAILS ---")
print(data.sample(5, random_state=42)[["label", "message"]])