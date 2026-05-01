"""Iris Dataset"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('archive/Iris.csv')

X = df.drop(columns=['Species', 'Id'])
y = df['Species']

le = LabelEncoder()
y = le.fit_transform(y)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

n_samples,n_features = X_train.shape

lr = 0.01
epochs = 50
n_classes = 3

W = np.zeros((n_classes,n_features))
b = np.zeros(n_classes)

for c in range(n_classes):
    y_binary = np.where(y_train == c, 1, -1).flatten()
    for epoch in range(epochs):
        for i in range(n_samples):
            linear_output = np.dot(X_train[i],W[c]) + b[c]
            y_pred = np.sign(linear_output)

            if y_pred != y_binary[i]:
                W[c] = W[c] + lr * y_binary[i] * X_train[i]
                b[c] = b[c] + lr * y_binary[i]

def predict(X):
    scores = np.dot(X,W.T) + b
    return np.argmax(scores,axis=1)

train_pred = predict(X_train)
test_pred = predict(X_test)

train_acc = np.mean(train_pred == y_train)
test_acc = np.mean(test_pred == y_test)

print("Training Accuracy:",train_acc)
print("Testing Accuracy:",test_acc)

"""diabetes Dataset"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('archive/diabetes.csv')
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values
y = np.where(y == 0, -1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

learning_rate = 0.01
epochs = 50

n_samples, n_features = X_train.shape

w = np.zeros(n_features)
b = 0

for epoch in range(epochs):
    for i in range(n_samples):
        linear_output = np.dot(X_train[i], w) + b
        y_pred = np.sign(linear_output)

        if y_pred != y_train[i]:
            w = w + learning_rate * y_train[i] * X_train[i]
            b = b + learning_rate * y_train[i]

def predict(X):
    score = np.dot(X, w.T) + b
    return np.sign(score)

train_pred = predict(X_train)
test_pred = predict(X_test)

train_accuracy = np.mean(train_pred == y_train)
test_accuracy = np.mean(test_pred == y_test)

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)


