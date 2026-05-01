"""Iris Dataset"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

df = pd.read_csv("archive/Iris.csv")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

cmap = {
    "Iris-setosa": 0,
    "Iris-versicolor": 1,
    "Iris-virginica": 2
}
y = np.array([cmap[v] for v in y])

nc = 3
y_onehot = np.zeros((len(y), nc))

for k in range(len(y)):
    y_onehot[k, y[k]] = 1

X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

input_size = X_train.shape[1]
hidden_size = 6
output_size = 3

lr = 0.01
epochs = 500
batch_size = 16

W1 = np.random.randn(input_size, hidden_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size)
b2 = np.zeros((1, output_size))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

ns = X_train.shape[0]

for ep in range(epochs):

    si = np.random.permutation(ns)
    X_train = X_train[si]
    y_train = y_train[si]

    for s in range(0, ns, batch_size):

        X_batch = X_train[s:s + batch_size]
        y_batch = y_train[s:s + batch_size]

        z1 = np.dot(X_batch, W1) + b1
        a1 = sigmoid(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)

        err = a2 - y_batch

        dW2 = np.dot(a1.T, err) / len(X_batch)
        db2 = np.sum(err, axis=0, keepdims=True) / len(X_batch)

        h_err = np.dot(err, W2.T) * sigmoid_derivative(a1)

        dW1 = np.dot(X_batch.T, h_err) / len(X_batch)
        db1 = np.sum(h_err, axis=0, keepdims=True) / len(X_batch)

        W2 -= lr * dW2
        b2 -= lr * db2

        W1 -= lr * dW1
        b1 -= lr * db1

def predict(X):

    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    return np.argmax(a2, axis=1)

train_pred = predict(X_train)
test_pred = predict(X_test)

train_true = np.argmax(y_train, axis=1)
test_true = np.argmax(y_test, axis=1)

train_acc = accuracy_score(train_true, train_pred)
test_acc = accuracy_score(test_true, test_pred)

print("Training Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)



"""Diabetes"""


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)

def train_network(X, y, lr=0.01, epochs=3000):

    n_samples, n_features = X.shape

    hidden_neurons = 5

    W1 = np.random.randn(n_features, hidden_neurons)
    b1 = np.zeros((1, hidden_neurons))

    W2 = np.random.randn(hidden_neurons, 1)
    b2 = np.zeros((1,1))

    for i in range(epochs):
        z1 = np.dot(X, W1) + b1
        a1 = sigmoid(z1)

        z2 = np.dot(a1, W2) + b2
        y_pred = sigmoid(z2)

        error = y_pred - y

        dz2 = error * sigmoid_derivative(y_pred)
        dW2 = np.dot(a1.T, dz2) / n_samples
        db2 = np.sum(dz2) / n_samples

        dz1 = np.dot(dz2, W2.T) * sigmoid_derivative(a1)
        dW1 = np.dot(X.T, dz1) / n_samples
        db1 = np.sum(dz1) / n_samples

        W2 -= lr * dW2
        b2 -= lr * db2

        W1 -= lr * dW1
        b1 -= lr * db1


    return W1, b1, W2, b2

def predict(X, W1, b1, W2, b2):
    a1 = sigmoid(np.dot(X, W1) + b1)
    y_pred = sigmoid(np.dot(a1, W2) + b2)

    return (y_pred > 0.5).astype(int)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

df = pd.read_csv("archive/diabetes.csv")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values.reshape(-1,1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2
)

W1, b1, W2, b2 = train_network(X_train, y_train)

train_preds = predict(X_train, W1, b1, W2, b2)
test_preds = predict(X_test, W1, b1, W2, b2)

print("Training Accuracy:", accuracy(y_train, train_preds))
print("Testing Accuracy:", accuracy(y_test, test_preds))


