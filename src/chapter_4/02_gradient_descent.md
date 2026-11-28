# Linear Regression: SVD vs. Gradient Descent

## 1. Computational Complexity (Big O)

Big O describes how computational requirements grow with input size.

- **m** – number of observations (rows).
- **n** – number of features (columns).

For dense data, Linear Regression using SVD has approximate complexity:

**O(mn²)** when m ≥ n.

Key points:
- Increasing observations increases computation approximately linearly (with fixed n).
- Increasing features is more expensive due to matrix operations.
- Large feature spaces require more computational resources and memory.

## 2. SVD vs. Gradient Descent

| SVD (Direct Method) | Gradient Descent |
|---|---|
| Directly solves least-squares problem | Iteratively optimises parameters |
| Uses matrix decomposition | Uses gradients |
| No learning rate required | Requires learning rate |
| No iterative convergence process | Requires convergence criteria |
| Can be expensive with many features | Can scale better for large datasets |

SVD is numerically stable and provides a direct least-squares solution. Gradient Descent can be more suitable for large-scale datasets.

## 3. Gradient Descent

Gradient Descent minimises the Mean Squared Error (MSE) by iteratively updating model parameters (weights and bias).

**Process:**
1. Initialise model parameters.
2. Calculate predictions.
3. Calculate MSE (prediction error).
4. Calculate the gradient (partial derivatives of MSE with respect to each parameter).
5. Update all parameters in the opposite direction of the gradient.
6. Repeat until convergence or maximum iterations.

Types:
- **Batch GD:** Uses the entire dataset for each update.
- **SGD:** Uses one observation per update.
- **Mini-batch GD:** Uses a small subset of observations per update.

## 4. Learning Rate and Tolerance

**Learning Rate (α)** determines the size of each parameter update.

- Too small: slow convergence.
- Too large: may overshoot the minimum or fail to converge.
- Appropriate: stable convergence towards the minimum.

**Tolerance (ε)** defines how small the gradient norm must become before stopping.

- Small gradient norm means the loss function is relatively flat.
- If the gradient norm falls below tolerance, optimisation stops.
- Maximum iterations provide an additional stopping limit.

**Important:** Tolerance measures convergence, not prediction accuracy (MSE).

## Key Takeaways

- SVD directly solves the least-squares problem.
- Gradient Descent iteratively minimises MSE.
- More observations generally increase computation linearly when features are fixed.
- More features significantly increase computational complexity.
- Learning Rate controls update size; Tolerance controls the stopping condition.