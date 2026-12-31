import pandas as pd
from pathlib import Path
from email import policy
from email.parser import BytesParser

# Locate project folders
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw" / "data" / "raw"
OUTPUT_FILE = BASE_DIR / "data" / "spamassassin_emails.csv"

# Define our email collections and labels
collections = {
    "easy_ham": "ham",
    "spam": "spam"
}

# Store extracted emails
emails = []

# Count files we couldn't process
skipped = 0


# Extract the text body from an email
def extract_email_body(message):

    text_parts = []

    for part in message.walk():

        # Only extract plain text
        if part.get_content_type() != "text/plain":
            continue

        # Ignore attachments
        if part.get_content_disposition() == "attachment":
            continue

        try:
            content = part.get_content()

        except Exception:
            payload = part.get_payload(decode=True)

            if payload is None:
                continue

            charset = part.get_content_charset() or "utf-8"
            content = payload.decode(charset, errors="replace")

        if isinstance(content, str):
            text_parts.append(content)

    return "\n".join(text_parts)


# Process each email collection
for folder_name, label in collections.items():

    folder = RAW_DIR / folder_name

    print(f"\nProcessing {folder_name}...")

    if not folder.is_dir():
        print(f"Folder not found: {folder}")
        print("Check your extracted folder names.")
        continue

    for file_path in folder.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.name.startswith("."):
            continue

        try:
            # Read the email file
            raw_email = file_path.read_bytes()

            # Parse the email
            message = BytesParser(
                policy=policy.default
            ).parsebytes(raw_email)

            # Extract subject and body
            subject = str(message.get("subject", "") or "")
            body = extract_email_body(message)

            # Combine subject and body
            full_message = f"Subject: {subject}\n{body}".strip()

            if not full_message:
                skipped += 1
                continue

            # Save email and its label
            emails.append({
                "label": label,
                "message": full_message
            })

        except Exception:
            skipped += 1


# Convert extracted emails into a DataFrame
df = pd.DataFrame(emails, columns=["label", "message"])

# Save the dataset
if df.empty:
    raise ValueError("No emails were extracted. Check the dataset folder paths!")
df.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\n===== DATASET CREATED =====")

print("Total emails:", len(df))

print("\nEmail categories:")
print(df["label"].value_counts())

print("\nFiles skipped:", skipped)

print("\nSaved to:", OUTPUT_FILE)