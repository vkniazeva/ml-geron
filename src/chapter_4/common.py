import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


def build_manual_regression(X, y):
    # X = 2 * np.random.rand(100, 1) # 100 random numbers from 0 to 1 - matrix of 100 * 1
    # y = 4 + 3 * X + np.random.randn(100, 1) # following the normal distribution to inject a noise

    plt.figure(figsize=(8,6))
    plt.scatter(X, y, alpha=0.6, color="blue")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    # plt.show()

    X_b = np.c_[np.ones((100,1)), X] # adding a column of 1 as intercept - matrix of (100, 2)
    theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y) # normal equation
    # matrix size = number of features + 1 (intercept)
    print(theta_best)

    X_new = np.array([[0], [2]]) # matrix 2 * 1
    X_new_b = np.c_[np.ones((2, 1)), X_new] # matrix 2 * 2 [(1, 0) (1, 2)]

    y_predict = X_new_b.dot(theta_best) # predicted value based on the found model params
    print(y_predict)

    plt.plot(X_new, y_predict, "r-")
    plt.plot(X, y, "b.")
    plt.axis([0, 2, 0, 15])
    # plt.show()

def build_linear_regression(X, y):
    lin_reg = LinearRegression()
    lin_reg.fit(X, y)
    X_new = np.array([[0], [2]])
    X_b = np.c_[np.ones((100, 1)), X]
    print(f"Linear reg intercept: {lin_reg.intercept_}")
    print(f"Linear reg coef: {lin_reg.coef_}")
    print(f"Prediction: {lin_reg.predict(X_new)}")

    print("Checking with scipy least squares")
    theta_best_svd, residuals, rank, s = np.linalg.lstsq(X_b, y, rcond=1e-6)
    print(theta_best_svd)
    print(np.linalg.pinv(X_b).dot(y))


    # stochastic gradient descent
    # n_epochs = 50
    # t0, t1 = 5, 50 # learning schedule hyperparams
    #
    # def learning_schedule(t):
    #     return t0 / (t + t1)
    #
    # theta = np.random.randn(2,1) #random initialization
    #
    # for epoch in range(n_epochs):
    #     for i in range(m):
    #         random_index = np.random.randint(m)
    #         xi = X_b[random_index:]



def main():
    X = 2 * np.random.rand(100, 1)  # 100 random numbers from 0 to 1 - matrix of 100 * 1
    y = 4 + 3 * X + np.random.randn(100, 1)  # following the normal distribution to inject a noise

    print("Manual linear regression")
    build_manual_regression(X, y)

    print("sklearn regression")
    build_linear_regression(X, y)


if __name__ == "__main__":
    main()



