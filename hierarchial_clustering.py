
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def agglomerative_custom(data, k=3, link_type='single'):
    total_points = data.shape[0]
    group_dict = {idx: [idx] for idx in range(total_points)}
   
    distance_table = np.zeros((total_points, total_points))
    for a in range(total_points):
        for b in range(total_points):
            if a == b:
                distance_table[a, b] = np.inf
            else:
                distance_table[a, b] = np.linalg.norm(data[a] - data[b])

    active_ids = list(range(total_points))
   
    while len(active_ids) > k:
        smallest = np.inf
        pair = (-1, -1)

        for x_i, a in enumerate(active_ids):
            for x_j in range(x_i + 1, len(active_ids)):
                b = active_ids[x_j]
                if distance_table[a, b] < smallest:
                    smallest = distance_table[a, b]
                    pair = (a, b)

        a, b = pair
        group_dict[a].extend(group_dict[b])
        del group_dict[b]
        active_ids.remove(b)

        for c in active_ids:
            if c != a:
                if link_type == 'single':
                    updated = min(distance_table[a, c], distance_table[b, c])
                elif link_type == 'complete':
                    updated = max(distance_table[a, c], distance_table[b, c])
                else:
                    updated = (distance_table[a, c] + distance_table[b, c]) / 2

                distance_table[a, c] = updated
                distance_table[c, a] = updated

    final_labels = np.zeros(total_points, dtype=int)
    for label_id, (_, members) in enumerate(group_dict.items()):
        for m in members:
            final_labels[m] = label_id

    return final_labels

def remap_labels(true_y, cluster_y):
    new_labels = np.zeros_like(cluster_y)
    for grp in np.unique(cluster_y):
        idx_mask = (cluster_y == grp)
        if np.sum(idx_mask) > 0:
            dominant = np.bincount(true_y[idx_mask]).argmax()
            new_labels[idx_mask] = dominant
    return new_labels

def assign_new_points(train_X, train_labels, test_X):
    center_map = {}
    for lbl in np.unique(train_labels):
        center_map[lbl] = np.mean(train_X[train_labels == lbl], axis=0)

    predictions = []
    for sample in test_X:
        dist_dict = {lbl: np.linalg.norm(sample - ctr) for lbl, ctr in center_map.items()}
        predictions.append(min(dist_dict, key=dist_dict.get))

    return np.array(predictions)

iris = load_iris()
X = iris.data
y = iris.target

# dataset = pd.read_csv('archive/diabetes.csv')
# X = dataset.iloc[:, :-1].values
# y = dataset.iloc[:, -1].values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)

sc = StandardScaler()
X_tr_scaled = sc.fit_transform(X_tr)
X_te_scaled = sc.transform(X_te)

#cluster_output = agglomerative_custom(X_tr_scaled, k=3, link_type='single')
cluster_output = agglomerative_custom(X_tr_scaled, k=3, link_type='complete')


mapped_train = remap_labels(y_tr, cluster_output)

pred_test = assign_new_points(X_tr_scaled, mapped_train, X_te_scaled)

train_acc = accuracy_score(y_tr, mapped_train)
test_acc = accuracy_score(y_te, pred_test)

print(f"Train Accuracy: {train_acc * 100:.2f}%")
print(f"Test Accuracy:  {test_acc * 100:.2f}%")




