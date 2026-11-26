# Linear Regression – Key Concepts

## 1. Generating Training Data

We generate 100 random observations (X) between 0 and 2.

Target values (y) are generated using:

`y = 4 + 3 * X + noise`

Where:
- **4** – intercept (where the line crosses the Y-axis).
- **3** – slope (how much Y changes when X increases by one).
- **Noise** – random variation added to the data.

The model does not know the original coefficients. Its task is to estimate them from the data.

![linear_reg_new.png](linear_reg_chart.png)

## 2. Preparing the Feature Matrix

We add a column of ones to X to account for the intercept.

The model can then be represented as:

`y_predicted = X_b * theta`

For one feature, we have two parameters: intercept and slope.

## 3. Training – Normal Equation

The goal is to find parameters that minimize the difference between actual and predicted values.

**Least Squares** minimizes the sum of squared prediction errors:

`SSE = sum((y - y_predicted)^2)`

The Normal Equation calculates the optimal parameters directly:

`theta = inverse(X_b.T * X_b) * X_b.T * y`

It does not require iterations or a learning rate.

## 4. Making Predictions (Inference)

After training, we provide new X values to the model.

It uses the learned parameters to calculate predictions:

`y_predicted = X_new * theta`

**Training** uses X and known y to learn parameters.

**Inference** uses new X values and learned parameters to predict y.

## 5. Scikit-Learn Linear Regression

Scikit-Learn provides a ready-to-use implementation of Linear Regression.

It estimates the intercept and feature coefficients using Least Squares and provides methods for making predictions.

The intercept is included automatically by default.

## 6. Rank, SVD and Pseudoinverse

**Matrix Rank**

Rank tells us how many linearly independent columns or rows a matrix contains.

Shape describes the matrix size; rank describes how much independent information it contains.

This matters because linearly dependent features can make a matrix non-invertible.

**SVD (Singular Value Decomposition)**

SVD decomposes a matrix into three matrices: U, Sigma and V-transpose.

It helps identify independent directions in the data and understand how much information each direction contains.

Very small singular values may indicate numerical instability or highly correlated features.

**Pseudoinverse (Moore-Penrose)**

A generalized version of a matrix inverse.

Unlike an ordinary inverse, it also works with non-square or rank-deficient matrices.

It can be calculated using SVD and used to solve Least Squares problems.

## 7. Normal Equation vs Gradient Descent

All these approaches aim to minimize prediction errors, but work differently:

- **Normal Equation:** calculates parameters directly using linear algebra.
- **Least Squares solver:** numerically solves the least squares problem.
- **Gradient Descent:** iteratively updates parameters using gradients and a learning rate.

For ordinary Linear Regression with MSE, the loss function is convex, meaning every local minimum is also a global minimum.

## Key Takeaways

- Linear Regression learns the relationship between input features and target values.
- Least Squares minimizes squared prediction errors.
- Normal Equation calculates parameters directly.
- SVD helps decompose matrices and handle numerical issues.
- Pseudoinverse generalizes the ordinary matrix inverse.
- Training learns parameters; inference uses them to make predictions.