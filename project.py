import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

class MyLinearRegression:
    def __init__(
            self,
            learning_rate = 0.01,
            epochs = 1000
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = 0

    def fit(self, X, y):
        self.costs = []
        # initialising the weights and bias

        n_features = X.shape[1]
        self.w = np.zeros((n_features, 1))

        # optimization:

        self.mean = np.mean(X, axis = 0)
        self.std = np.std(X, axis = 0)

        X = (X - self.mean) / self.std

        # repeting the process for number of epochs
        for _ in range(self.epochs):

            # Gradient Descent
            prediction = X @ self.w + self.b
            error = prediction - y
            dw = X.T @ error / X.shape[0]
            db = np.mean(error)

            # updation of weights and bias:
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            cost = np.mean(error ** 2)

            self.costs.append(cost)

    def predict(self, X):
        if self.w is None:
            raise ValueError("Model is not fitted yet. Please call the fit method before predicting.")
        X = (X - self.mean) / self.std
        return X @ self.w + self.b

Study_hours = np.random.rand(500000,1) * 15
attendance = np.random.rand(500000,1) * 50 + 50
sleep = np.random.rand(500000,1) * 6 + 4
assignment_completion = np.random.rand(500000,1) * 100
coding_practice = np.random.rand(500000,1) * 5 + 5

X = np.hstack(
    [Study_hours, attendance, sleep, assignment_completion, coding_practice]
)

true_w = np.array([[2], [0.5], [2.5], [0.2], [2]])

true_b = -45

noise = np.random.rand(500000,1) - 0.5

y = X @ true_w + true_b + noise

y = np.clip(y, 0, 100)  # Ensure y is within the range [0, 100]

model = MyLinearRegression(learning_rate = 0.01, epochs = 500)

model.fit(X, y)

prediction = model.predict(np.array([[9, 70, 5, 80, 5]]))  # Example input for prediction using my linear regression model

print(prediction)  #output for my imputs

model2 = LinearRegression()

model2.fit(X, y)

prediction2 = model2.predict([[9, 70, 5, 80, 5]])  # Example input for prediction using sklearn's linear regression model

print(prediction2)  #Output for my inputs

plt.plot(model.costs)
plt.grid()
plt.xlabel("Epoch")
plt.ylabel("Cost")
plt.title("Training Cost")
plt.show()