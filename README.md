# Student Performance Prediction

A machine learning project that predicts a student's performance score using multiple factors.

## Features

The model uses five factors:

- Study hours
- Attendance
- Sleep duration
- Assignment completion
- Coding practice

## Model

This project implements Multiple Linear Regression from scratch using NumPy.

The custom implementation includes:

- Feature standardization
- Weight and bias initialization
- Gradient descent
- Mean Squared Error
- Prediction
- Training cost tracking

The project also compares the custom implementation with Scikit-learn's `LinearRegression`.

## Dataset

The dataset is synthetically generated for educational purposes.

The target represents a simulated performance score between 0 and 100. The relationships between the features and target are assumed for the purpose of demonstrating multiple linear regression.

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-learn

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
