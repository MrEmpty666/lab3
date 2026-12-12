"""Эксперименты: experiment_results.json и REPORT.md (без графиков)."""
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (compare_classical_models, compute_metrics,
                           train_linear_regression, train_logistic_classifier)

SEED, TEST = 42, 0.2

# --- 1. Регрессия ---
df = pd.read_csv("Student_Performance.csv")
df["Extracurricular Activities"] = (
    df["Extracurricular Activities"]
    .astype(str).str.strip().str.lower()
    .map({"yes": 1, "no": 0}).fillna(0).astype(float)
)
X = df.drop(columns="Performance Index").to_numpy(float)
y = df["Performance Index"].to_numpy(float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST, random_state=SEED)
reg_data = RegressionInput(Xtr, ytr, Xte, yte)
reg = train_linear_regression(reg_data)
mse = float(np.mean((np.asarray(reg.predictions) - yte) ** 2))

# --- 2. Классификация ---
g = pd.read_csv("german.csv", sep=";")
yc = g.iloc[:, 0].to_numpy(int)
if set(np.unique(yc)) == {1, 2}:
    yc = (yc == 1).astype(int)
Xc = g.iloc[:, 1:].to_numpy(float)
Xtrc, Xtec, ytrc, ytec = train_test_split(Xc, yc, test_size=TEST, random_state=SEED, stratify=yc)
cls_data = ClassificationInput(Xtrc, ytrc, Xtec, ytec)
own = train_logistic_classifier(cls_data)
base = compare_classical_models(cls_data)

metrics = {
    "own_logistic": asdict(compute_metrics(ytec, own.probabilities)),
    "logistic_regression": asdict(base.logistic_regression),
    "decision_tree": asdict(base.decision_tree),
    "knn": asdict(base.knn),
}

# --- 3. JSON ---
payload = {"linear_regression": {"test_mse": mse}, "classification": metrics}
with open("experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

# --- 4. REPORT.md (без графиков) ---
names = {
    "own_logistic": "Собственная логистическая (GD)",
    "logistic_regression": "sklearn LogisticRegression",
    "decision_tree": "DecisionTreeClassifier",
    "knn": "KNN (k=5)",
}
rows = "\n".join(
    f"| {names[k]} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | "
    f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
    for k, m in metrics.items()
)
best = max(metrics, key=lambda k: metrics[k]["roc_auc"])
diff = abs(metrics["own_logistic"]["roc_auc"] - metrics["logistic_regression"]["roc_auc"])

report = f"""# Лабораторная №3 — линейные модели

## Данные и подготовка
- Student_Performance.csv: {len(y)} строк, {X.shape[1]} признаков; цель — Performance Index;
  Extracurricular Activities переведён в 0/1; split {len(ytr)}/{len(yte)} (random_state={SEED}).
- german.csv: {len(yc)} строк, {Xc.shape[1]} признаков; цель — Creditability (первый столбец);
  стратифицированный split {len(ytrc)}/{len(ytec)}; доля класса 1 в test: {np.mean(ytec):.3f}.
- Признаки стандартизованы (z-score по train); веса собственных моделей пересчитаны в исходный масштаб.

## Гипотезы и эксперименты
- Batch GD сойдётся при параметрах контракта: регрессия lr={reg_data.learning_rate}, {reg_data.epochs} эпох;
  классификация lr={cls_data.learning_rate}, {cls_data.epochs} эпох.
- Ход обучения на train:
  - MSE: {reg.loss_history[0]:.2f} → {reg.loss_history[-1]:.2f};
  - BCE: {own.loss_history[0]:.4f} → {own.loss_history[-1]:.4f}; старт ln 2 ≈ 0.6931.

## Метрики
Регрессия (test): MSE = {mse:.4f}, RMSE = {mse ** 0.5:.4f}.

| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
{rows}

## Выводы
- Собственная реализация близка к sklearn (|ΔAUC| = {diff:.4f}); разрыв объясняется
  L2-регуляризацией sklearn (C=1.0) и критерием останова решателя.
- Лучшая модель по ROC-AUC: {names[best]} ({metrics[best]['roc_auc']:.4f}).
- Дерево решений склонно переобучаться на малой выборке; KNN чувствителен к масштабу
  признаков и даёт грубые вероятности (ступенчатая ROC-кривая).

## Воспроизводимость
- Запуск: `python experiments.py` (оба CSV рядом со скриптом).
- random_state={SEED}, test_size={TEST}; гиперпараметры — дефолты контракта.
- Все числа выше и в experiment_results.json получены одним запуском.
"""
with open("REPORT.md", "w", encoding="utf-8") as f:
    f.write(report)

print(json.dumps(payload, ensure_ascii=False, indent=2))