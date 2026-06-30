# Salary Prediction QA Pipeline

## Overview

This project implements an end-to-end quality assurance workflow for an employee salary prediction model. The objective is to ensure that the model is statistically reliable before deployment by addressing multicollinearity, selecting the optimal model complexity, and validating regression assumptions.

## Problem Statement

A workforce analytics company wants to build a salary prediction model. Before deployment, the following quality assurance tasks must be completed:

1. Detect and remove multicollinear features using Variance Inflation Factor (VIF).
2. Select the best polynomial degree using 5-fold cross-validation.
3. Perform residual diagnostics and statistical testing on the final model.

The dataset contains employee-related features such as experience, education, city tier, role level, industry, years in industry, total tenure, and salary.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* SciPy
* Statsmodels
* Matplotlib
* Seaborn

## Project Workflow

### 1. Data Preparation

* Construct the dataset from the provided employee records.
* Apply one-hot encoding to the categorical `industry` feature.
* Separate features and target variable (`salary`).

### 2. Multicollinearity Detection Using VIF

* Compute Variance Inflation Factor (VIF) manually.
* Iteratively remove the feature with the highest VIF.
* Continue until all remaining features have VIF values below 10.
* Print the VIF table and removed feature during each iteration.

### 3. Polynomial Degree Selection

* Evaluate polynomial degrees from 1 to 6.
* Use a Scikit-Learn Pipeline consisting of:

  * PolynomialFeatures
  * StandardScaler
  * LinearRegression
* Perform 5-fold cross-validation.
* Select the degree with the highest mean R² score.
* Apply Occam's Razor by preferring the simpler model when performance is within one standard deviation of the best model.

### 4. Model Training

* Split the cleaned dataset into training and testing sets.
* Train the final regression model using the selected polynomial degree.

### 5. Residual Diagnostics

The following diagnostic plots are generated:

* Residuals vs Fitted Values
* Scale-Location Plot
* Q-Q Plot
* Histogram with KDE Overlay

### 6. Statistical Tests

#### Shapiro-Wilk Test

Used to evaluate whether residuals follow a normal distribution.

* p-value > 0.05 → PASS
* p-value ≤ 0.05 → FAIL

#### Breusch-Pagan Test

Used to detect heteroscedasticity.

* p-value > 0.05 → PASS
* p-value ≤ 0.05 → FAIL

A log transformation of the target variable is recommended only if heteroscedasticity is detected.

## Expected Results

* Multicollinear features are removed iteratively.
* An optimal polynomial degree is selected using cross-validation.
* Residual diagnostics confirm model assumptions.
* Statistical test results are displayed with PASS/FAIL interpretations.

## How to Run

1. Open the notebook in Google Colab.
2. Run all cells sequentially.
3. Review the VIF removal process.
4. Review cross-validation results.
5. Inspect residual diagnostic plots and statistical test outputs.

## Author

Tarun Karn
