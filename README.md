# CodeAlpha - Disease Prediction from Medical Data

## Task
Build a machine learning classification model using medical data to classify breast tumour records as benign or malignant.

## Dataset
Breast Cancer Wisconsin dataset included in Scikit-learn. No separate dataset download is required.

- 0 = malignant
- 1 = benign

## Algorithms
1. Logistic Regression
2. Random Forest

## Steps
1. Load the medical dataset.
2. Separate input features and target labels.
3. Split the data into training and testing sets.
4. Train both classification algorithms.
5. Compare accuracy and print confusion matrices and classification reports.
6. Save the better-performing model.

## Requirements
- Python 3.9 or newer
- NumPy
- Pandas
- Scikit-learn
- Joblib

## How to run
```bash
python -m pip install -r requirements.txt
python main.py
```

## Output
The program displays the accuracy, confusion matrix, precision, recall and F1-score for both models. It saves the better model as `disease_prediction_model.joblib`.

## Project structure
- `main.py` - data loading, model training and evaluation
- `requirements.txt` - required Python libraries

## Disclaimer
This is an educational machine learning project using a public dataset. It is not intended for clinical use and must not be used to diagnose patients.
