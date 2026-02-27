# 🩺 Insurance Premium Prediction using Machine Learning

This project predicts **annual medical insurance expenses** based on demographic and lifestyle attributes using multiple regression techniques, culminating in a **tuned Gradient Boosting model**.
The application is deployed as an interactive **Streamlit web app**.

---

## 🚀 Live Application (Streamlit Cloud)

🔗 **Live Demo:**
👉 **https://insurance-price-prediction-huowzh6ccuj3577iz9xaeu.streamlit.app/**

---

## 📌 Problem Statement

Insurance companies determine premiums based on risk factors such as age, BMI, smoking habits, and family size.
The goal of this project is to **model insurance pricing behavior** and predict medical insurance expenses using historical data, while balancing **accuracy, interpretability, and generalization**.

---

## 🧠 Project Workflow

1. Problem formulation & data understanding
2. Data inspection and validation
3. Exploratory Data Analysis (EDA)
4. Feature engineering and encoding
5. Train–test split
6. Baseline linear regression
7. Regularized regression (Ridge & Lasso)
8. Non-linear modeling with Gradient Boosting
9. Hyperparameter tuning (RandomizedSearchCV & GridSearchCV)
10. Model evaluation & error analysis
11. Business insights and conclusions
12. Deployment using Streamlit

---

## 📊 Dataset Overview

**Features used:**

* `age` – Age of the insured individual
* `sex` – Gender
* `bmi` – Body Mass Index
* `children` – Number of dependents
* `smoker` – Smoking status
* `region` – Residential region

**Target:**

* `expenses` – Annual medical insurance cost

---

## 🤖 Models Implemented

| Model                        | Test R²   |
| ---------------------------- | --------- |
| Linear Regression            | ~0.78     |
| Ridge Regression             | ~0.78     |
| Lasso Regression             | ~0.78     |
| Gradient Boosting (Baseline) | ~0.88     |
| Gradient Boosting (Tuned)    | **~0.88** |

> Performance plateaus indicate a **data-imposed ceiling**, not underfitting.

---

## 🔍 Key Insights

* **Smoking status** is the dominant driver of insurance expenses
* **BMI and age** significantly impact costs, especially when combined with smoking
* Linear models capture global trends, but **non-linear interactions** are critical
* Extreme medical costs are harder to predict due to missing clinical information

---

## 📉 Error Analysis Summary

* Errors are centered around zero → **no systematic bias**
* Error variance increases for high-expense individuals
* Smokers exhibit higher prediction uncertainty
* Remaining errors stem from **unobserved risk factors**, not model limitations

---

## 🖥️ Streamlit Application

The Streamlit app allows users to:

* Enter customer details interactively
* Apply the same preprocessing as the training pipeline
* Get real-time insurance expense predictions using the trained model

**Tech stack:**

* Python
* scikit-learn
* Streamlit
* Pandas & NumPy

---

## 📁 Repository Structure

```text
insurance-repo/
│
├── app.py
├── insurance_gradient_boosting_model.pkl
├── requirements.txt
├── .gitignore
├── README.md
└── insurance.ipynb
     
```

## 🧪 Deployment

The application is deployed using **Streamlit Community Cloud**.
The trained model is loaded via pickle, and inference is performed using consistent preprocessing logic.

---

## ⚠️ Disclaimer

This application is for **educational and demonstration purposes only**.
Predictions do not account for individual medical history or clinical conditions and should not be used for real insurance pricing decisions.
