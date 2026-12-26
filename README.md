# Diabetes Prediction Using Machine Learning

This project predicts whether a person has diabetes, using a dataset of 100,000 records with 13 input features.

## The Challenge
The data is imbalanced: only about 8.5% of test records are diabetic. A model that always predicts "no diabetes" would score about 91% accuracy while finding no diabetics, so I focused on precision, recall and F1-score.

## Method
1. Preprocessed the data and encoded categorical features
2. Split it into 80% training and 20% testing, stratified by class
3. Used SMOTE on training data only to balance the classes
4. Trained a linear SVM
5. Trained a Random Forest and compared decision thresholds with 5-fold cross-validation

## Results
| Model | Precision | Recall | F1-score | Evaluated on |
|---|---|---|---|---|
| Linear SVM | 0.42 | 0.88 | 0.57 | Test set |
| Random Forest (threshold 0.4) | 0.58 | 0.84 | 0.68 | Cross-validation |

I chose a threshold of 0.4 to keep recall high, because missing a diabetic person is more costly than a false alarm.

## Tools
Python, scikit-learn, imbalanced-learn, Jupyter Notebook

## How to Run
1. Install the libraries: `pip install pandas numpy scikit-learn imbalanced-learn jupyter`
2. Download the dataset: (https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
3. Open `diabetes_prediction.ipynb` and run all cells

## Limitations
This is a learning project and should not be used for medical diagnosis.
