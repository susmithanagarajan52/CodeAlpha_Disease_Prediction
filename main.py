"""
CodeAlpha Task 4: Disease Prediction from Medical Data
Educational classification example using the Breast Cancer Wisconsin dataset.
Run: python main.py
"""
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the built-in Breast Cancer Wisconsin dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# In this dataset: 0 = malignant, 1 = benign
print("Dataset loaded successfully.")
print("Number of records:", len(X))
print("Number of features:", X.shape[1])
print("Classes: 0 = malignant, 1 = benign")

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Create two classification models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

# 4. Train and evaluate each model
best_model = None
best_accuracy = -1
best_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"{name} accuracy: {accuracy * 100:.2f}%")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Classification report:")
    print(classification_report(
        y_test, predictions, target_names=data.target_names
    ))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# 5. Save the best model
joblib.dump(best_model, "disease_prediction_model.joblib")
print(f"\nBest model: {best_name}")
print(f"Best test accuracy: {best_accuracy * 100:.2f}%")
print("Model saved as disease_prediction_model.joblib")

print("\nNote: This is an educational machine learning project,")
print("not a medical diagnosis tool.")
