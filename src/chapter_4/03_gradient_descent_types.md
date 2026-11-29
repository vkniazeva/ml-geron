# Gradient Descent Optimization Methods for Linear Regression

Gradient Descent methods iteratively optimise Linear Regression parameters by minimising the Mean Squared Error (MSE).

The main difference between them is how much training data is used to calculate each gradient update.

## 1. Batch Gradient Descent (BGD)

**How it works:**
- Uses the entire training dataset to calculate the gradient.
- Updates all model parameters once per iteration.
- Produces relatively stable and accurate gradient estimates.

**Hyperparameters:**
- `learning_rate` – controls the update step size.
- `n_iterations` – maximum number of iterations.
- `tolerance` – stopping threshold based on convergence.

**Computational characteristics:**
- One update: O(m × n).
- One epoch-equivalent pass: O(m × n).
- Large datasets require more computation per update.
- Memory requirements can be significant because the entire dataset is processed together.

**When to use:**
- Small and medium-sized datasets.
- When the entire dataset fits comfortably in memory.
- When stable gradient updates are preferred.

## 2. Stochastic Gradient Descent (SGD)

**How it works:**
- Uses one randomly selected observation per gradient update.
- Updates model parameters after each observation.
- Produces noisier updates but can make progress quickly.

**Hyperparameters:**
- `learning_rate` – controls the update step size.
- `n_epochs` – number of training passes.
- `learning_rate_schedule` – controls how the learning rate changes.
- `tolerance` – convergence threshold.
- Additional parameters may include regularisation strength and shuffling.

**Computational characteristics:**
- One update: O(n).
- One epoch (m updates): approximately O(m × n).
- Requires less memory per update.
- Supports incremental / online learning.

**When to use:**
- Large datasets with many observations.
- Data streams and continuously arriving observations.
- When incremental training is required.
- When processing the entire dataset at once is impractical.

Scikit-Learn implementation: `SGDRegressor`.

## 3. Mini-batch Gradient Descent

**How it works:**
- Uses a small subset of observations (mini-batch) to calculate each gradient.
- Updates model parameters after processing each batch.
- Combines the stability of Batch GD with the efficiency of SGD.

**Hyperparameters:**
- `learning_rate` – controls the update step size.
- `batch_size` – number of observations per update.
- `n_epochs` – number of training passes.
- `tolerance` – convergence threshold.

**Computational characteristics:**
- One update: O(b × n), where b is batch size.
- One epoch: approximately O(m × n).
- Fewer updates per epoch than SGD.
- More stable gradient estimates than SGD.
- Can benefit from efficient vectorised matrix operations.

**When to use:**
- Medium and large datasets.
- When full-batch processing is expensive.
- When a balance between computational efficiency and gradient stability is needed.

Mini-batch Gradient Descent is commonly implemented manually or using frameworks such as PyTorch. Scikit-Learn's `SGDRegressor` implements SGD, not a separate mini-batch mode.

---

## 4. Comparison

| Characteristic | Batch GD | SGD | Mini-batch GD |
|---|---|---|---|
| Samples per update | m | 1 | b |
| Updates per epoch | 1 | m | ~m/b |
| Gradient stability | High | Low | Medium |
| Online learning | No | Yes | Possible |
| Memory per update | High | Low | Medium |
| Learning rate required | Yes | Yes | Yes |
| Feature scaling | Recommended | Important | Important |

## 5. Observations vs. Features: What Matters?

Let:
- **m** = number of observations (rows).
- **n** = number of features (columns).
- **b** = mini-batch size.

**Increasing observations (m):**
- Batch GD processes all observations on every update.
- SGD processes one observation per update.
- Mini-batch GD processes only a subset per update.

SGD and Mini-batch GD are therefore useful when working with large datasets or when full-dataset processing is impractical.

**Increasing features (n):**
- All three methods require more computations as the number of features increases.
- The cost of each gradient update grows approximately linearly with n.
- A high-dimensional dataset can still be computationally expensive, regardless of the optimisation method.

Unlike direct matrix decomposition methods such as SVD, Gradient Descent does not require expensive matrix factorisation.

## 6. Practical Considerations

- **Feature Scaling:** Standardisation is important for efficient convergence, especially when features have different scales.
- **Learning Rate:** Too small leads to slow convergence; too large may cause oscillations or divergence.
- **Tolerance:** Defines when the optimisation process should stop because further improvements are sufficiently small.
- **Maximum Iterations:** Provides a safety limit for training.
- **Regularisation:** Ridge or Lasso penalties can help control overfitting, especially with many features.

## Key Takeaways

- **Batch GD:** Best suited to smaller datasets that fit comfortably in memory.
- **SGD:** Useful for very large datasets and online learning.
- **Mini-batch GD:** A practical compromise between Batch GD and SGD.
- Increasing observations mainly affects the total amount of work per epoch.
- Increasing features increases the cost of every gradient calculation.
- Feature scaling and learning rate selection are essential for efficient convergence.