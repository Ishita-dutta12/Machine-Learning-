import pandas as pd
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("archive/Salary_dataset.csv")

df["Salary"] = (df["Salary"] > df["Salary"].median()).astype(int)

X = df.drop(columns=["Salary"])
y = df["Salary"]

X = X.astype(float)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = X_train.tolist()
y_train = y_train.tolist()
X_test = X_test.tolist()
y_test = y_test.tolist()

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def predict_prob(X, weights):
    return [sigmoid(sum(w * x for w, x in zip(weights, row))) for row in X]

def predict(X, weights):
    probs = predict_prob(X, weights)
    return [1 if p >= 0.5 else 0 for p in probs]

def gradient_descent(X, y, lr=0.01, epochs=5000):
    s = len(X)
    f = len(X[0])
    w = [0.0] * f

    for _ in range(epochs):
        p = predict_prob(X, w)
        g = [0.0] * f

        for i in range(s):
            error = p[i] - y[i]
            for j in range(f):
                g[j] += error * X[i][j]

        for j in range(f):
            w[j] -= (lr * g[j]) / s

    return w

def accuracy(y_true, y_pred):
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    return correct / len(y_true)

X_train = [[1] + row for row in X_train]
X_test = [[1] + row for row in X_test]

w = gradient_descent(X_train, y_train, lr=0.01, epochs=5000)

y_pred = predict(X_test, w)

acc = accuracy(y_test, y_pred)
print("Accuracy:", acc)


