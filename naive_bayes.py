
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def fit_gnb(features, targets):
    total_rows, total_cols = features.shape
    label_set = np.unique(targets)
    params = {}

    for lbl in label_set:
        subset = features[targets == lbl]
        params[lbl] = {
            "mean": np.mean(subset, axis=0),
            "var": np.var(subset, axis=0),
            "prior": subset.shape[0] / total_rows
        }

    return params, label_set

def gaussian_density(x_vec, mu_vec, var_vec):
    tiny = 1e-8
    exp_term = np.exp(-0.5 * ((x_vec - mu_vec) ** 2) / (var_vec + tiny))
    norm_term = np.sqrt(2 * np.pi * (var_vec + tiny))
    return exp_term / norm_term

def gnb_predict(X_test, learned_params, label_set):
    outputs = []

    for sample in X_test:
        scores = []
        for lbl in label_set:
            log_prior = np.log(learned_params[lbl]["prior"])
            probs = gaussian_density(
                sample,
                learned_params[lbl]["mean"],
                learned_params[lbl]["var"]
            )
            log_likelihood = np.sum(np.log(probs + 1e-10))
            scores.append(log_prior + log_likelihood)

        best_idx = int(np.argmax(scores))
        outputs.append(label_set[best_idx])

    return np.array(outputs)

def build_cm(actual, predicted, label_set):
    n = len(label_set)
    mapping = {label_set[i]: i for i in range(n)}
    mat = np.zeros((n, n), dtype=int)

    for a, p in zip(actual, predicted):
        mat[mapping[a], mapping[p]] += 1

    return mat

def macro_f1(actual, predicted, label_set):
    cm = build_cm(actual, predicted, label_set)
    k = len(label_set)
    f1_vals = []

    for i in range(k):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        if tp == 0:
            f1_vals.append(0)
        else:
            prec = tp / (tp + fp + 1e-10)
            rec = tp / (tp + fn + 1e-10)
            f1_vals.append(2 * prec * rec / (prec + rec + 1e-10))

    return np.mean(f1_vals)

df = pd.read_csv(r"C:\Users\rajha\Music\ML\ML Sem\archive\Iris.csv")

X = df.drop("Species", axis=1).to_numpy()
y = df["Species"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

params, labels = fit_gnb(X_train, y_train)

y_out = gnb_predict(X_test, params, labels)

acc = np.mean(y_out == y_test)
print("\nAccuracy:", acc * 100)

conf_mat = build_cm(y_test, y_out, labels)
print("\nConfusion Matrix:\n", conf_mat)

print("\nF1 Score:", macro_f1(y_test, y_out, labels))


