# House Price Prediction

## Overview
A machine learning project that predicts house prices using Linear Regression 
and Random Forest Regression, built with Python, Pandas, Scikit-learn, and Matplotlib.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Features
- Comprehensive EDA with correlation analysis and visualizations
- Automated preprocessing: encoding, scaling, and outlier handling
- Dual model comparison: Linear Regression vs Random Forest Regressor
- Evaluation metrics: R², MAE, RMSE

## How to Run
1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Run: `python main.py`

## Results

### Linear Regression
- **R² Score:** -15.1115
- **MAE:** 213,089.12
- **RMSE:** 1,548,197.65

### Random Forest Regressor (Best Model)
- **R² Score:** 0.6420
- **MAE:** 115,078.43
- **RMSE:** 230,779.09

(Screenshots available in /screenshots folder)

## Future Improvements
- Add XGBoost or Gradient Boosting models
- Deploy using Streamlit or Flask
- Add hyperparameter tuning with GridSearchCV
