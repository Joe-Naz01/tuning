# Model Tuning & Hyperparameter Optimization 

This repository demonstrates the systematic process of tuning machine learning models to achieve peak performance. Using the **Indian Liver Patient dataset**, the project explores exhaustive search methods to find the optimal configurations for tree-based estimators.

## Project Overview
The performance of a machine learning model often depends on its hyperparameters. This project addresses the "black box" nature of these settings by implementing **GridSearchCV** to automate the search for the best model parameters. It covers both classification (predicting disease presence) and regression (predicting continuous outcomes) scenarios.

## Key Features
* **Automated Hyperparameter Tuning**: Implementation of `GridSearchCV` with 5-fold cross-validation to prevent overfitting.
* **Parameter Grids**: Optimization of core tree parameters including `max_depth`, `min_samples_leaf`, and `n_estimators`.
* **Clinical Data Preprocessing**: Data cleaning, handling missing values, and categorical encoding for medical features.
* **Multi-Metric Evaluation**: Utilizing **ROC AUC** for classification and **RMSE** (Root Mean Squared Error) for regression model benchmarking.

## Tech Stack
* **Language**: Python
* **Machine Learning**: `scikit-learn` (GridSearchCV, DecisionTreeClassifier, RandomForestRegressor)
* **Data Handling**: `pandas`

## Dataset Information
* **Dataset**: [Indian Liver Patient Dataset](https://www.kaggle.com/datasets/uciml/indian-liver-patient-records), [Bike Sharing](https://www.kaggle.com/competitions/bike-sharing-demand)

##  Setup & Installation

### 1. Environment Configuration
Create a dedicated environment to manage dependencies:

```bash
# Create and activate environment
git clone https://github.com/Joe-Naz01/tuning.git
cd tuning
jupyter notebook

conda create -n ml_tuning python=3.10 -y
conda activate ml_tuning

# Install required packages
pip install -r  requirements.txt