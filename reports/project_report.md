# Customer Churn Prediction in Telecommunications

## Abstract
Customer churn is a major challenge in telecommunication services. Losing subscribers directly impacts revenue and growth. This project builds an end-to-end Machine Learning system using the Kaggle Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`), covering the Python ML ecosystem (NumPy, SciPy, Pandas, Matplotlib, Scikit-learn, Mglearn-style plotting, XGBoost), statistical hypothesis testing, pipeline preprocessing, model comparison, evaluation, and an interactive web dashboard.

## 1. Introduction & Problem Statement
Predict binary churn (`0` = Stay, `1` = Leave) from customer demographics, service subscriptions, contract terms, and billing attributes.

## 2. Objectives
- Analyze customer behavior and identify key churn drivers.
- Perform statistical significance tests using SciPy.
- Train and compare Logistic Regression, Random Forest, and XGBoost inside reproducible Scikit-learn pipelines.
- Provide actionable retention insights and a web-based prediction dashboard.

## 3. Methodology & Workflow
1. Data Collection & Understanding (`Pandas`, `NumPy`)
2. Data Cleaning (`TotalCharges` coercion/imputation, `customerID` removal)
3. Exploratory Data Analysis & Hypothesis Testing (`Matplotlib`, `Seaborn`, `SciPy`)
4. Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, stratified `train_test_split`)
5. Model Training & Tuning (`LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`, `GridSearchCV`)
6. Evaluation & Deployment (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, Confusion Matrix, ROC/PR curves, Feature Importance, Flask Web App)
