# AI Project 2 - Data Classification Using AI

A supervised machine learning classification project built using Python, Scikit-Learn, and Streamlit. This project uses the Iris flower dataset and the K-Nearest Neighbors (KNN) algorithm to classify flowers into Setosa, Versicolor, and Virginica species.

This project was developed as part of the DecodeLabs Artificial Intelligence Internship Program.

---

## Project Overview

The objective of this project is to build a supervised machine learning classification system capable of learning patterns from historical data and predicting the class of new unseen data.

The project demonstrates the complete machine learning pipeline:

```text
Dataset Loading
      ↓
Data Exploration
      ↓
Train-Test Split
      ↓
Feature Scaling
      ↓
KNN Model Training
      ↓
Prediction
      ↓
Model Evaluation
      ↓
Interactive User Prediction
```

---

## Problem Statement

Build a basic classification model using a small dataset.

Requirements:

- Load and understand a dataset
- Split data into training and testing sets
- Apply a classification algorithm
- Train and evaluate the model
- Generate predictions on new data

---

## Architecture Diagram

![Architecture](architecture.png)

---

## Workflow Diagram

![Workflow](workflow.png)

---

## Demo Preview

![Demo](demo.png)

---

## Dataset Used

### Iris Dataset

The Iris dataset is one of the most widely used datasets in machine learning.

### Features

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

### Target Classes

- Iris Setosa
- Iris Versicolor
- Iris Virginica

### Dataset Statistics

- Total Samples: 150
- Features: 4
- Classes: 3

---

## Technologies Used

### Programming Language

- Python

### Frontend

- Streamlit

### Machine Learning

- Scikit-Learn

### Data Processing

- Pandas
- NumPy

### Visualization

- Matplotlib

### Development Tools

- Git
- GitHub

---

## Machine Learning Workflow

### Step 1: Dataset Loading

The Iris dataset is loaded using Scikit-Learn.

Tasks performed:

- Load features
- Load labels
- Convert data into DataFrame
- Display dataset preview

---

### Step 2: Data Understanding

Dataset inspection includes:

- Feature analysis
- Target class analysis
- Sample count
- Feature count
- Class distribution

---

### Step 3: Train-Test Split

The dataset is divided into:

- Training data
- Testing data

Implementation:

- 80% Training
- 20% Testing
- Random State = 42
- Stratified Sampling

---

### Step 4: Feature Scaling

Feature scaling is implemented using StandardScaler.

Purpose:

- Normalize feature values
- Improve distance-based KNN performance
- Prevent larger-valued features from dominating the model

---

### Step 5: Model Training

Algorithm used:

- K-Nearest Neighbors (KNN)

How KNN works:

1. Select K nearest neighbors
2. Measure distances
3. Find nearest data points
4. Assign the majority class

The project allows users to change:

- K value
- Test size

using Streamlit controls.

---

### Step 6: Prediction

The model predicts flower species using:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Custom user input is accepted through the Streamlit interface.

---

## Model Performance

The machine learning model was trained using the Iris dataset and evaluated using standard classification metrics.

### Results

- Dataset: Iris Flower Dataset
- Number of Classes: 3
- Algorithm: K-Nearest Neighbors (KNN)
- Accuracy: 95%+
- Features Used:
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width

Replace the accuracy value with your actual result if your app displays a different score.

---

## Evaluation Metrics

The project evaluates performance using:

### Accuracy Score

Measures the number of correct predictions out of total predictions.

### F1 Score

Measures the balance between precision and recall.

### Confusion Matrix

Displays correct classifications and misclassifications.

### Classification Report

Provides:

- Precision
- Recall
- F1 Score
- Support

---

## Interactive Prediction System

Users can manually enter:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The application predicts:

- Flower species
- Prediction probabilities

This demonstrates real-time machine learning inference.

---

## Streamlit Features

- Dataset preview
- Dataset metrics
- Hyperparameter controls
- Accuracy and F1 score display
- Confusion matrix
- Classification report
- Real-time prediction interface

---

## Project Structure

```text
ai-project-2-data-classification
│
├── README.md
├── LICENSE
├── app.py
├── requirements.txt
├── architecture.png
├── workflow.png
└── demo.png
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/VishwaSabaris/ai-project-2-data-classification.git
cd ai-project-2-data-classification
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

---

## Skills Demonstrated

- Machine Learning
- Supervised Learning
- Classification Models
- Data Preprocessing
- Feature Engineering
- Model Evaluation
- Scikit-Learn
- Streamlit Deployment
- Python Development
- Git and GitHub

---

## Learning Outcomes

Through this project, I learned:

1. Fundamentals of supervised learning
2. Dataset preparation techniques
3. Feature scaling importance
4. Train-test splitting methodology
5. KNN algorithm implementation
6. Machine learning evaluation metrics
7. Confusion matrix interpretation
8. Building AI-powered web applications
9. Interactive machine learning deployment
10. End-to-end machine learning workflow

---

## Future Improvements

- Add multiple classification algorithms
- Hyperparameter tuning
- Model comparison dashboard
- Cloud deployment
- Dataset visualization
- Confusion matrix visualization
- Joblib model saving and loading
- Docker support
- Streamlit Cloud deployment

---

## Portfolio Value

This project demonstrates practical experience in:

- Artificial Intelligence
- Machine Learning
- Classification Systems
- Data Preprocessing
- Model Evaluation
- Interactive AI Applications

It serves as a beginner-to-intermediate machine learning portfolio project suitable for AI internships, machine learning internships, data science internships, and entry-level AI roles.

---

## Author

**Vishwa Sabaris V**

B.E. Computer Science and Engineering (Artificial Intelligence & Machine Learning)

Kalaignar Karunanidhi Institute of Technology (KIT), Coimbatore

---

## License

This project is licensed under the MIT License.
