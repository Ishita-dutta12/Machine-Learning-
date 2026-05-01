import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

def target_encode(df, target_col):
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(df.groupby(col)[target_col].mean())
    return df

def impute_features(X):
    imputer = SimpleImputer(strategy="mean")
    return imputer.fit_transform(X)

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)

def initialize_params(n_features):
    W = np.zeros((n_features, 1))
    b = 0.0
    return W, b

def compute_gradients(X, y, W, b):
    n = X.shape[0]
    y_pred = X @ W + b
    error = y_pred - y
    dW = (2 / n) * (X.T @ error)
    db = (2 / n) * np.sum(error)
    return dW, db

def update_params(W, b, dW, db, lr):
    W = W - lr * dW
    b = b - lr * db
    return W, b

def train(X_train, y_train, lr=0.01, epochs=2000):
    W, b = initialize_params(X_train.shape[1])
    for _ in range(epochs):
        dW, db = compute_gradients(X_train, y_train, W, b)
        W, b = update_params(W, b, dW, db, lr)
    return W, b

def predict(X, W, b):
    return X @ W + b

def evaluate(X_train, y_train, X_test, y_test, W, b):
    train_preds = predict(X_train, W, b)
    test_preds  = predict(X_test,  W, b)
    print("Training MSE:", mean_squared_error(y_train, train_preds))
    print("Testing MSE:",  mean_squared_error(y_test,  test_preds))
    print("Training R²:", r2_score(y_train, train_preds))
    print("Testing R²:",  r2_score(y_test,  test_preds))

df = pd.read_csv(r"C:\Users\rajha\Music\ML\ML Sem\archive\Bike_Price_Prediction.csv")

df = target_encode(df, target_col="Price")

X = df.drop(columns=["Price", "S.no"]).astype(float).values
y = df["Price"].astype(float).values.reshape(-1, 1)

X = impute_features(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

X_train, X_test = scale_features(X_train, X_test)

W, b = train(X_train, y_train, lr=0.01, epochs=2000)

evaluate(X_train, y_train, X_test, y_test, W, b)
print(df.shape)


