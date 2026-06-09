import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score


st.set_page_config(
    page_title="AI Project 2 - Data Classification",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Project 2: Data Classification Using AI")
st.write("Iris flower classification using K-Nearest Neighbors algorithm.")

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="target")

target_names = iris.target_names

st.subheader("Dataset Preview")
df = X.copy()
df["species"] = y.map(lambda value: target_names[value])
st.dataframe(df.head(10))

st.subheader("Dataset Information")
col1, col2, col3 = st.columns(3)
col1.metric("Samples", len(df))
col2.metric("Features", X.shape[1])
col3.metric("Classes", len(target_names))

st.write("Classes:", ", ".join(target_names))

st.subheader("Model Settings")

test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
k_value = st.slider("K Value", 1, 15, 5, 2)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=k_value)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")
cm = confusion_matrix(y_test, predictions)

st.subheader("Model Evaluation")

metric1, metric2 = st.columns(2)
metric1.metric("Accuracy", f"{accuracy * 100:.2f}%")
metric2.metric("F1 Score", f"{f1:.4f}")

st.subheader("Confusion Matrix")

fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_xticks(range(len(target_names)))
ax.set_yticks(range(len(target_names)))
ax.set_xticklabels(target_names)
ax.set_yticklabels(target_names)

for i in range(len(target_names)):
    for j in range(len(target_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

st.pyplot(fig)

st.subheader("Classification Report")

report = classification_report(
    y_test,
    predictions,
    target_names=target_names,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())

st.subheader("Try Your Own Prediction")

sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, value=0.2)

if st.button("Predict Flower Species"):
    user_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    user_data_scaled = scaler.transform(user_data)
    prediction = model.predict(user_data_scaled)[0]
    probability = model.predict_proba(user_data_scaled)[0]

    st.success(f"Predicted Species: {target_names[prediction]}")

    probability_df = pd.DataFrame({
        "Species": target_names,
        "Probability": probability
    })

    st.dataframe(probability_df)

st.subheader("Project Summary")
st.write("""
This project demonstrates a complete supervised learning workflow:
1. Loading the Iris dataset
2. Understanding dataset features and classes
3. Splitting data into training and testing sets
4. Applying StandardScaler for feature scaling
5. Training a K-Nearest Neighbors classifier
6. Evaluating the model using accuracy, confusion matrix, classification report, and F1 score
7. Predicting flower species from custom user input
""")
