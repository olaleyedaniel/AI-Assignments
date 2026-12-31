# AI Spam Filtering System

## Project Description
An AI-powered email classification system that uses Machine Learning and Natural Language Processing to classify emails as Spam or Ham.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Joblib
- Tkinter

## Features
- Email dataset processing
- Text processing using TF-IDF
- Spam classification
- Class balancing
- Model evaluation
- Interactive desktop interface

## Installation
Create a virtual environment:
python -m venv .venv

Activate it on Windows:
.\.venv\Scripts\Activate.ps1

Install dependencies:
pip install pandas scikit-learn joblib

## Running the Project
Download and prepare the dataset:
python prepare_data.py
python build_dataset.py

Train the model:
python train_model.py

Launch the application:
python app.py

## Model Performance
The class-weighted model achieved 98.82% accuracy on a test set of 591 emails.

## Author
Daniel

## Project Status
Under development.
