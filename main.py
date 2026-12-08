
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Загрузка исходных данных
X, digit = load_digits(return_X_y=True)

# Нормализация данных
X = X / 16

# Разделение данных на три группы: source, adaptation, test
Xs, Xr, ds, dr = train_test_split(
    X, digit, test_size=0.4, stratify=digit, random_state=42)
Xa, Xt, da, dt = train_test_split(
    Xr, dr, test_size=0.5, stratify=dr, random_state=42)
ya, yt = da % 2, dt % 2

# Сохранение кастомного датасета для четности
custom = pd.DataFrame(Xa, columns=[f'p{i}' for i in range(64)])
custom['parity'] = ya
custom.to_csv('custom_parity.csv', index=False)

# Проверка размеров полученных наборов
print('Размеры:', len(Xs), len(Xa), len(Xt))

# Обучение исходной сети для распознавания цифр
base = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                     random_state=42, early_stopping=True)
base.fit(Xs, ds)

# Получение весов первого скрытого слоя
W = base.coefs_[0].copy()
b = base.intercepts_[0].copy()

# Создание новых признаков для адаптации (замораживаем веса первого слоя)
def features(data):
    return np.maximum(0, data @ W + b)

# Вычисление признаков для адаптивного набора
features_a = features(Xa)

# Обучение модели для новой задачи (четность или нечетность)
adapt_model = LogisticRegression(solver='lbfgs')
adapt_model.fit(features_a, ya)

# Эксперимент 1: обучение с нуля
new_base = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                         random_state=42, early_stopping=True)
new_base.fit(Xa, ya)
accuracy_new_base = new_base.score(Xt, yt)

# Эксперимент 2: заморозка весов первого слоя
frozen_features = features(Xt)
frozen_model = LogisticRegression(solver='lbfgs')
frozen_model.fit(frozen_features, yt)
accuracy_frozen = frozen_model.score(frozen_features, yt)

# Эксперимент 3: полная адаптация (без замораживания)
full_adapt_model = MLPClassifier(hidden_layer_sizes=(32,),
                                 max_iter=300, random_state=42, early_stopping=True)
full_adapt_model.fit(Xt, yt)
accuracy_full_adapt = full_adapt_model.score(Xt, yt)

# Запись результатов экспериментов в файл readme
with open("README.md", "w") as f:
    f.write("# Результаты лабораторной работы\n")
    f.write(f"\nЭксперимент 1: Обучение с нуля (Accuracy): {accuracy_new_base:.4f}\n")
    f.write(f"Эксперимент 2: Замороженные веса (Accuracy): {accuracy_frozen:.4f}\n")
    f.write(f"Эксперимент 3: Полная адаптация (Accuracy): {accuracy_full_adapt:.4f}\n")
