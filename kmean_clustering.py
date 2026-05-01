import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.metrics import accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
class KMeans:
    def __init__(self, k=3, max_iter=100):
        self.k = k
        self.max_iter = max_iter

    def fit(self, X):
        n_samples, n_features = X.shape
        random_idx = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_idx]
        for _ in range(self.max_iter):
            self.labels = self.assign_clusters(X)
            new_centroids = np.array([
                X[self.labels == i].mean(axis=0) for i in range(self.k)
            ])
            if np.all(self.centroids == new_centroids):
                break
            self.centroids = new_centroids
    def predict(self, X):
        return self.assign_clusters(X)

    def assign_clusters(self, X):
        dist = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(dist, axis=1)


def mapping(y_true, y_pred):
    labels = np.zeros_like(y_pred)

    for i in np.unique(y_pred):
        mask = (y_pred == i)
        labels[mask] = mode(y_true[mask], keepdims=True)[0]

    return labels


df = pd.read_csv('archive/Iris.csv')
# df = pd.read_csv('archive/diabetes.csv')
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

le = LabelEncoder()
y = le.fit_transform(y)

cat_col = X.select_dtypes(include=['object']).columns
num_col = X.select_dtypes(exclude=['object']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_col),
        ('num', StandardScaler(), num_col)
    ]
)

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=42)

xtrain = preprocessor.fit_transform(xtrain)
xtest = preprocessor.transform(xtest)

kmeans = KMeans(k=3)  
kmeans.fit(xtrain)

y_pred = kmeans.predict(xtest)

test_labels = mapping(ytest, y_pred)
acc = accuracy_score(ytest, test_labels)
print("Accuracy:", acc)



