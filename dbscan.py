import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def euclidean(p1, p2):
    return np.linalg.norm(p1 - p2)


def region_query(data, point_idx, eps):
    neighbors = []
    for i in range(len(data)):
        if euclidean(data[point_idx], data[i]) <= eps:
            neighbors.append(i)
    return neighbors


def expand_cluster(data, labels, point_idx, neighbors, cluster_id, eps, min_samples):
    labels[point_idx] = cluster_id

    i = 0
    while i < len(neighbors):
        n_point = neighbors[i]

        if labels[n_point] == -1:  
            labels[n_point] = cluster_id

        elif labels[n_point] == 0: 
            labels[n_point] = cluster_id
            new_neighbors = region_query(data, n_point, eps)

            if len(new_neighbors) >= min_samples:
                neighbors += new_neighbors

        i += 1


def dbscan_custom(data, eps=0.8, min_samples=5):
    n = len(data)
    labels = np.zeros(n)   
    cluster_id = 0

    for point_idx in range(n):
        if labels[point_idx] != 0:
            continue

        neighbors = region_query(data, point_idx, eps)

        if len(neighbors) < min_samples:
            labels[point_idx] = -1  
        else:
            cluster_id += 1
            expand_cluster(data, labels, point_idx, neighbors, cluster_id, eps, min_samples)

    return labels.astype(int)


def remap_labels(true_y, cluster_y):
    new_labels = np.zeros_like(cluster_y)
    for grp in np.unique(cluster_y):
        if grp == -1:
            continue
        idx = (cluster_y == grp)
        dominant = np.bincount(true_y[idx]).argmax()
        new_labels[idx] = dominant
    return new_labels


def assign_new_points(train_X, train_labels, test_X):
    predictions = []
    for sample in test_X:
        distances = np.linalg.norm(train_X - sample, axis=1)
        nearest = np.argmin(distances)
        predictions.append(train_labels[nearest])
    return np.array(predictions)


iris = load_iris()
X = iris.data
y = iris.target


X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)


sc = StandardScaler()
X_tr_scaled = sc.fit_transform(X_tr)
X_te_scaled = sc.transform(X_te)


cluster_output = dbscan_custom(X_tr_scaled, eps=0.8, min_samples=5)


mapped_train = remap_labels(y_tr, cluster_output)


pred_test = assign_new_points(X_tr_scaled, mapped_train, X_te_scaled)


train_acc = accuracy_score(y_tr, mapped_train)
test_acc = accuracy_score(y_te, pred_test)

print(f"Train Accuracy: {train_acc * 100:.2f}%")
print(f"Test Accuracy:  {test_acc * 100:.2f}%")