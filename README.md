# AI Project 2: Data Classification Using AI

## Project Overview

This project demonstrates a basic supervised machine learning classification workflow using the Iris dataset.

The model classifies Iris flowers into three species:

- Setosa
- Versicolor
- Virginica

## Objective

To build a classification model using a small dataset and evaluate its performance using standard machine learning metrics.

## Key Features

- Loads the Iris dataset
- Displays dataset preview
- Splits data into training and testing sets
- Applies feature scaling using StandardScaler
- Trains a K-Nearest Neighbors classifier
- Evaluates model accuracy
- Displays confusion matrix
- Calculates F1 score
- Provides custom flower species prediction

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- Matplotlib

## Machine Learning Workflow

1. Load dataset
2. Understand features and target classes
3. Split data into training and testing sets
4. Apply feature scaling
5. Train KNN classification model
6. Predict test data
7. Evaluate using accuracy, confusion matrix, classification report, and F1 score
8. Predict custom user input

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
