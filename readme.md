# 🚢 Titanic Survival Prediction using Machine Learning

## 📌 Project Overview
This project is a beginner-level Machine Learning application that predicts whether a passenger survived the Titanic disaster based on features such as age, gender, passenger class, fare, and embarkation point.

The goal of this project is to understand the complete Machine Learning workflow including data preprocessing, feature engineering, model training, and evaluation.

---

## 🎯 Problem Statement
Given passenger details, predict:
- 0 → Did not survive  
- 1 → Survived  

This is a binary classification problem.

---

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code

---

## 📊 Dataset
- Titanic dataset (from `sklearn.datasets.fetch_openml`)
- Contains passenger information like:
  - Age
  - Sex
  - Fare
  - Passenger class
  - Embarkation point

---

## ⚙️ Workflow

### 1. Data Loading
Loaded Titanic dataset using Scikit-learn OpenML.

### 2. Data Cleaning
- Handled missing values in age, fare, and embarked columns
- Removed irrelevant features

### 3. Feature Engineering
- Converted categorical variables:
  - male → 0, female → 1
  - embarked (S, C, Q) → numeric values

### 4. Model Training
- Split dataset into training and testing sets (80/20)
- Applied Logistic Regression model

### 5. Model Evaluation
- Accuracy Score used for evaluation
- Confusion matrix analyzed predictions

---

## 📈 Results
- Model Accuracy: **77%**
- Model successfully learned patterns from passenger data to predict survival probability.

---

## 🚀 How to Run This Project

### 1. Clone the repository
```bash
git clone https://github.com/Anaskhan1709/titanic-survival-prediction.git