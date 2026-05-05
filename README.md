# Melbourne House Price Regression

This project is a machine learning regression project for predicting Melbourne house prices using the Melbourne House Prices dataset. The project compares linear and non-linear regression models, applies preprocessing, feature selection, hyperparameter tuning, model evaluation, and exports the best model for deployment using Streamlit.

## 📌 Overview

The goal of this project is to predict house prices based on several housing-related features such as number of rooms, property type, selling method, postcode, region name, property count, and distance.

This project is divided into two notebooks:

- Notebook 1 compares Lasso Regression and Ridge Regression.
- Notebook 2 compares Decision Tree Regression and Random Forest Regression.

The best model is selected based on regression evaluation metrics and exported as a Pickle file for use in a Streamlit application.

## ✨ Features

- Load Melbourne House Prices dataset
- Perform Exploratory Data Analysis
- Check missing values, duplicate data, and outliers
- Handle missing values in the target variable
- Encode categorical features using OneHotEncoder
- Split data into training and testing sets
- Build regression pipelines using scikit-learn
- Compare StandardScaler and MinMaxScaler
- Apply feature selection using SelectKBest and SelectPercentile
- Tune model parameters using GridSearchCV
- Evaluate models using R², MSE, MAE, and RMSE
- Visualize scatterplot matrix
- Visualize residual plots for training and testing data
- Visualize feature-to-target relationships
- Compare predicted and actual values
- Save the best model using Pickle
- Prepare deployment using Streamlit

## 🧠 Models Compared

### Notebook 1: Linear Regression Models
- Lasso Regression
- Ridge Regression

### Notebook 2: Non-Linear Regression Models
- Decision Tree Regression
- Random Forest Regression

## 🛠️ Tech Stack

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Streamlit
- Pickle

## 📁 Dataset

This project uses the Melbourne House Prices dataset.

The target variable is:

- `Price`

The selected features include:

- `Rooms`
- `Type`
- `Method`
- `Postcode`
- `Regionname`
- `Propertycount`
- `Distance`

## 📊 Evaluation Metrics

The models are evaluated using:

- R² Score
- Mean Squared Error / MSE
- Mean Absolute Error / MAE
- Root Mean Squared Error / RMSE

## Streamlit

https://projekuasmlpingouin-fsrzjsnjdzpfgqghf7kjsj.streamlit.app/

## 📌 Best Model

The best-performing model is Random Forest Regression.

```txt
R² Test  : 0.7012
MSE Test : 115603134751.70
MAE Test : 195620.88
RMSE Test: 340004.61

