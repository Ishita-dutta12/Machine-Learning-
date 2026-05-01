
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("archive/diabetes.csv")
# df = pd.read_csv("archive/Iris.csv")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

y = np.where(y == 0, -1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

samples, features = X_train.shape
alpha = np.zeros(samples)
learning_rate = 0.001
epochs = 200

K = np.dot(X_train, X_train.T)

for epoch in range(epochs):
    for i in range(samples):
        grad = 1 - np.sum(alpha * y_train * y_train[i] * K[:, i])
        alpha[i] += learning_rate * grad

        if alpha[i] < 0:
            alpha[i] = 0

    constraint = np.sum(alpha * y_train)
    alpha -= (constraint * y_train) / samples

w = np.sum((alpha * y_train).reshape(-1, 1) * X_train, axis=0)

sv = alpha > 1e-5

b = np.mean(y_train[sv] - np.dot(X_train[sv], w))

def predict(X):
    return np.sign(np.dot(X, w) + b)

train_pred = predict(X_train)
test_pred = predict(X_test)

print("Training Accuracy:", np.mean(train_pred == y_train))
print("Testing Accuracy:", np.mean(test_pred == y_test))




