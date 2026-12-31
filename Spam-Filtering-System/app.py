import tkinter as tk
from pathlib import Path
import joblib

# Locate our project folder
BASE_DIR = Path(__file__).resolve().parent

# Locate our saved AI model
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"

# Check whether the model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model not found! Run train_model.py first."
    )

# Load our trained AI model
model = joblib.load(MODEL_PATH)


# Function to classify emails
def classify_email():

    email_text = email_input.get("1.0", tk.END).strip()

    # Check for empty input
    if not email_text:
        result_label.config(
            text="Please enter an email message.",
            fg="orange"
        )
        return

    # Predict the email category
    prediction = model.predict([email_text])[0]

    # Display the result
    if prediction == "spam":

        result_label.config(
            text="SPAM DETECTED!",
            fg="red"
        )

    else:

        result_label.config(
            text="LIKELY LEGITIMATE EMAIL (HAM)",
            fg="green"
        )


# Function to clear the input
def clear_email():

    email_input.delete("1.0", tk.END)

    result_label.config(
        text="Classification will appear here",
        fg="black"
    )


# Create the main application window
root = tk.Tk()

root.title("AI Spam Filtering System")

root.geometry("650x500")

root.configure(bg="#f2f4f7")


# Application heading
title_label = tk.Label(
    root,
    text="AI Spam Filtering System",
    font=("Arial", 22, "bold"),
    bg="#f2f4f7"
)

title_label.pack(pady=20)


# Instruction
instruction_label = tk.Label(
    root,
    text="Enter an email message below:",
    font=("Arial", 12),
    bg="#f2f4f7"
)

instruction_label.pack(pady=10)


# Email input box
email_input = tk.Text(
    root,
    height=10,
    width=65,
    font=("Arial", 11),
    wrap="word"
)

email_input.pack(pady=10, padx=20)


# Detect spam button
detect_button = tk.Button(
    root,
    text="Detect Spam",
    command=classify_email,
    font=("Arial", 12, "bold"),
    bg="#2563eb",
    fg="white",
    padx=20,
    pady=10
)

detect_button.pack(pady=10)


# Clear button
clear_button = tk.Button(
    root,
    text="Clear",
    command=clear_email,
    font=("Arial", 11),
    padx=20,
    pady=5
)

clear_button.pack(pady=5)


# Classification result
result_label = tk.Label(
    root,
    text="Classification will appear here",
    font=("Arial", 14, "bold"),
    bg="#f2f4f7",
    fg="black"
)

result_label.pack(pady=20)


# Start the application
root.mainloop()