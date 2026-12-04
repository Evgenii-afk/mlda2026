---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.16.4
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

<!-- #region id="UqqA7Jph8T2o" -->
## Деревья решений

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 11.12.2026

Жесткий дедлайн (50 баллов): 18.12.2026
<!-- #endregion -->

<!-- #region id="9iAZwRjCeAQO" -->
В данной домашней работе требуется реализовать разбиение элементов выборки в вершине дерева.
<!-- #endregion -->

<!-- #region id="7zl0dnOpd3xX" -->
$R$ - множество объектов в разбиваемой вершине, $j$ - номер признака, по которому происходит разбиение, $t$ - порог разбиения.

Критерий ошибки:

$$
Q(R, j, t) = \frac{|R_\ell|}{|R|}H(R_\ell) + \frac{|R_r|}{|R_m|}H(R_r) \to \min_{j, t}
$$

$R_\ell$ - множество объектов в левом поддереве, $R_r$ - множество объектов в правом поддереве.

$H(R)$ - критерий информативности, с помощью которого можно оценить качество распределения целевой переменной среди объектов множества $R$.
<!-- #endregion -->

```python executionInfo={"elapsed": 2409, "status": "ok", "timestamp": 1696944917459, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="kHeOJOhD-TVX"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
```

```python executionInfo={"elapsed": 5, "status": "ok", "timestamp": 1696944604231, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="D_kJdSOIKL2Z"
# Загрузим набор данных по недвижимости в Бостоне
data = pd.read_csv('boston_house_prices.csv')
data.head()
```

<!-- #region id="b1KE7WIFKp51" -->
**Описание набора данных:**  

Boston Housing содержит данные, собранные Службой переписи населения США (англ. U.S Census Service), касающиеся недвижимости в районах Бостона. Набор данных состоит из 13 признаков и 506 строк и также предоставляет такую информацию, как уровень преступности (CRIM), ставка налога на недвижимость (TAX), возраст людей, которым принадлежит дом (AGE), соотношение числа учащихся и преподавателей в районе (PTRATIO) и другие. Данный набор данных используется для предсказания следующих целевых переменных: средняя стоимость дома (MEDV) и уровень закиси азота (NOX).

Описание набора данных можно посмотреть здесь: https://www.cs.toronto.edu/~delve/data/boston/bostonDetail.html
<!-- #endregion -->

```python executionInfo={"elapsed": 407, "status": "ok", "timestamp": 1696945050297, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="3KLql08wLMKy"
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

X = pd.DataFrame(data, columns=feature_names, index=range(len(data)))
y = pd.DataFrame(data, columns=['MEDV'], index=range(len(data)))

X['target'] = y
```

```python executionInfo={"elapsed": 422, "status": "ok", "timestamp": 1696945067442, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="QMs9TfkuSme0"
X_train, X_test = train_test_split(X, test_size=0.25, random_state=13)
```

<!-- #region id="hirWI1Vw4Fle" -->
**Задание 1**: 
Реализуйте подсчет критерия ошибки. Для этого реализуйте функции для подсчета значения критерия информативности, а также для разбиения вершины.

В [лекции 12 «Деревья принятия решений»](../../lectures/lecture_12/lecture_12.md) для регрессии с квадратичной ошибкой $H(R)$ равен дисперсии целевой переменной в узле. В обоих весах используем размер родительской вершины $|R|$. Лекция максимизирует уменьшение ошибки $H(R)-Q(R,j,t)$. Для фиксированной вершины это даёт то же разбиение, что и минимизация $Q$ из задания.
<!-- #endregion -->

```python executionInfo={"elapsed": 531, "status": "ok", "timestamp": 1696945074754, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="5bGstPZ14Flf"
def H(R):
    """Вычислить критерий информативности для фиксированного набора объектов R.
    Предполагается, что последний столбец содержит целевое значение
    """
    return R.iloc[:, -1].to_numpy().var()


def split_node(R, feature, t):
    """
    Разделить фиксированный набор объектов R по признаку feature с пороговым значением t
    """
    left_mask = R[feature] <= t
    return R.loc[left_mask], R.loc[~left_mask]


def Q(R, feature, t):
    """
    Вычислить функционал качества для заданных параметров разделения
    """
    left, right = split_node(R, feature, t)
    if left.empty or right.empty:
        return np.inf
    return (len(left) * H(left) + len(right) * H(right)) / len(R)
```

<!-- #region id="z5vMn7Yu4Flg" -->
**Задание 2**:
Переберите все возможные разбиения обучающей выборки по одному из признаков и постройте график критерия ошибки в зависимости от значения порога.

Между двумя соседними различными значениями признака объекты распределяются одинаково, поэтому берём одну середину на каждый промежуток. Для первого графика используем `LSTAT`.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 493} executionInfo={"elapsed": 1006, "status": "ok", "timestamp": 1696945092152, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="73d0n-Ht4Flh" outputId="0f7492ef-479d-4f66-ac07-e5bd30418269"
def split_scores(R, feature):
    values = np.unique(R[feature])
    thresholds = (values[:-1] + values[1:]) / 2
    scores = [Q(R, feature, threshold) for threshold in thresholds]
    return thresholds, scores


thresholds_lstat, scores_lstat = split_scores(X_train, 'LSTAT')
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.plot(thresholds_lstat, scores_lstat)
ax.set(xlabel='Порог LSTAT', ylabel='Q(t)', title='Ошибка разбиения по LSTAT')
ax.grid(alpha=0.3)
plt.show()
```

<!-- #region id="cdNVqLH24Flj" -->
**Задание 3**:
Напишите функцию, находящую оптимальное разбиение данной вершины по данному признаку.
<!-- #endregion -->

```python executionInfo={"elapsed": 428, "status": "ok", "timestamp": 1696945125413, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="JnK6p2FU4Flk"
def get_optimal_split(R, feature):
    """Вернуть лучший порог и значения Q для всех порогов по возрастанию."""
    thresholds, scores = split_scores(R, feature)
    if not scores:
        return None, scores
    return thresholds[np.argmin(scores)], scores
```

<!-- #region id="WTwCYIgc4Fll" -->
**Задание 4**: 
Для первого разбиения найдите признак, показывающий наилучшее качество. Каков порог разбиения и значение качества? Постройте график критерия ошибки для данного признака в зависимости от значения порога.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 3139, "status": "ok", "timestamp": 1696945163220, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="GUl5daTc4Flo" outputId="23455857-fab8-472f-c760-504b732e147e"
best_feature, best_threshold, best_error = None, None, np.inf
for feature in feature_names:
    threshold, scores = get_optimal_split(X_train, feature)
    if scores and min(scores) < best_error:
        best_feature, best_threshold, best_error = feature, threshold, min(scores)

thresholds, scores = split_scores(X_train, best_feature)
print(f'Лучшее разбиение: {best_feature} ≤ {best_threshold:.4f}')
print(f'Дисперсия до разбиения: {H(X_train):.4f}')
print(f'Ошибка после разбиения Q: {best_error:.4f}')
print(f'Уменьшение ошибки: {H(X_train) - best_error:.4f}')

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.plot(thresholds, scores)
ax.scatter(best_threshold, best_error, color='tab:red', zorder=3, label='Минимум Q')
ax.set(xlabel=f'Порог {best_feature}', ylabel='Q(t)', title='Ошибка для лучшего признака')
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

На этой обучающей выборке минимум достигается при `RM ≤ 6,803`. После разбиения взвешенная дисперсия уменьшается с 82,4817 до 46,4261.

<!-- #region id="qaSseANG4Flq" -->
**Задание 5**:
 Изобразите разбиение визуально. Для этого постройте диаграмму рассеяния целевой переменной в зависимости от значения входного признака. Далее изобразите вертикальную линию, соответствующую порогу разбиения.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 563} executionInfo={"elapsed": 432, "status": "ok", "timestamp": 1696945203129, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="Cjw3cznv8Qn2" outputId="47553417-1bdc-43c5-f6f3-e932dba18b45"
left, right = split_node(X_train, best_feature, best_threshold)
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
ax.scatter(left[best_feature], left['target'], alpha=0.65, label=f'Левый узел ({len(left)})')
ax.scatter(right[best_feature], right['target'], alpha=0.65, label=f'Правый узел ({len(right)})')
ax.axvline(best_threshold, color='black', linestyle='--', label=f'Порог {best_threshold:.4f}')
ax.set(xlabel=best_feature, ylabel='MEDV, тыс. долларов', title='Первое разбиение обучающей выборки')
ax.legend()
plt.show()

print(f'Среднее MEDV в левом узле: {left["target"].mean():.2f}')
print(f'Среднее MEDV в правом узле: {right["target"].mean():.2f}')
```

**Задание 5**:
Постройте модель обучения с помощью библиотеки модуля [Decision Tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

model = DecisionTreeRegressor(criterion='squared_error', max_depth=3, random_state=13)
model.fit(X_train[feature_names], X_train['target'])

# Сверяем корень библиотечного дерева с ручным выбором.
root_feature = feature_names[model.tree_.feature[0]]
root_threshold = model.tree_.threshold[0]
assert root_feature == best_feature and np.isclose(root_threshold, best_threshold)

train_predictions = model.predict(X_train[feature_names])
test_predictions = model.predict(X_test[feature_names])
baseline = np.full(len(X_test), X_train['target'].mean())

print(f'RMSE на обучении: {np.sqrt(mean_squared_error(X_train["target"], train_predictions)):.2f}')
print(f'RMSE на тесте: {np.sqrt(mean_squared_error(X_test["target"], test_predictions)):.2f}')
print(f'RMSE постоянного прогноза на тесте: {np.sqrt(mean_squared_error(X_test["target"], baseline)):.2f}')
```

Корневое разбиение дерева совпало с ручным расчётом. Глубина ограничена тремя уровнями разбиения, чтобы сдержать рост дерева. На тестовой выборке RMSE дерева составила 6,14 тыс. долларов против 9,51 тыс. долларов у прогноза средним по обучающей выборке. На обучении RMSE ниже (3,62 тыс. долларов). Разрыв показывает, что дерево точнее предсказывает объекты, на которых обучалось.
