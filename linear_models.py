import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)
from grader_contracts import linear_models as contracts

def _prep(features, target):
    X = np.asarray(features, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X, np.asarray(target, dtype=float).ravel()


def _scale(X):
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    sigma[sigma == 0] = 1.0
    return mu, sigma


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучите собственную линейную регрессию на train и верните прогноз для test."""
    X, y = _prep(data.train_features, data.train_target)
    Xte, _ = _prep(data.test_features, data.test_target)
    mu, sigma = _scale(X)
    Xtr, Xte = (X - mu) / sigma, (Xte - mu) / sigma

    n, lr = len(y), float(data.learning_rate)
    w, b, history = np.zeros(X.shape[1]), 0.0, []
    for _ in range(int(data.epochs)):
        err = Xtr @ w + b - y
        history.append(float(np.mean(err ** 2)))
        w -= lr * (2.0 / n) * (Xtr.T @ err)
        b -= lr * 2.0 * float(err.mean())

    w_orig = w / sigma
    return RegressionResult(weights=w_orig, bias=float(b - mu @ w_orig),
                            loss_history=history, predictions=Xte @ w + b)


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучите собственный логистический классификатор на train и верните прогноз для test."""
    X, y = _prep(data.train_features, data.train_target)
    Xte, _ = _prep(data.test_features, data.test_target)
    mu, sigma = _scale(X)
    Xtr, Xte = (X - mu) / sigma, (Xte - mu) / sigma

    n, lr = len(y), float(data.learning_rate)
    w, b, history = np.zeros(X.shape[1]), 0.0, []
    for _ in range(int(data.epochs)):
        z = Xtr @ w + b
        history.append(float(np.mean(np.logaddexp(0.0, z) - y * z)))
        err = _sigmoid(z) - y
        w -= lr * (Xtr.T @ err) / n
        b -= lr * float(err.mean())

    p = _sigmoid(Xte @ w + b)
    w_orig = w / sigma
    return ClassificationResult(weights=w_orig, bias=float(b - mu @ w_orig),
                                loss_history=history, probabilities=p,
                                predictions=(p >= 0.5).astype(int))

def compute_metrics(y_true, probabilities) -> contracts.ClassificationMetrics:
    y_true = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()
    pred = (p >= 0.5).astype(int)
    return contracts.ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_true, p)),
        accuracy=float(accuracy_score(y_true, pred)),
        precision=float(precision_score(y_true, pred, zero_division=0)),
        recall=float(recall_score(y_true, pred, zero_division=0)),
        f1=float(f1_score(y_true, pred, zero_division=0)),
    )

def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравните готовые Logistic Regression, Decision Tree и KNN на одном split.

    После запуска запишите реальные результаты в experiment_results.json:
    {"linear_regression":{"test_mse": число},
     "classification":{"own_logistic": {"roc_auc": ..., "accuracy": ..., "precision": ..., "recall": ..., "f1": ...},
                       "logistic_regression": {...}, "decision_tree": {...}, "knn": {...}}}.
    """
    X, y = _prep(data.train_features, data.train_target)
    Xte, yte = _prep(data.test_features, data.test_target)
    mu, sigma = _scale(X)
    Xtr, Xte = (X - mu) / sigma, (Xte - mu) / sigma

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }
    out = {}
    for name, model in models.items():
        model.fit(Xtr, y.astype(int))
        out[name] = compute_metrics(yte, model.predict_proba(Xte)[:, 1])
    return BaselineComparisonResult(**out)
