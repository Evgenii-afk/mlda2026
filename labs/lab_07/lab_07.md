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

<!-- #region id="african-marble" editable=true slideshow={"slide_type": ""} -->
# Логистическая регрессия и метод ближайших соседей
<!-- #endregion -->

**Цель работы:** получение практических навыков использования модели логистической регрессии и метода ближайших соседей.

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 27.11.2026

Жесткий дедлайн (50 баллов): 04.12.2026

<!-- #region id="sought-brooklyn" -->
## Логистическая регрессия

Метод логистической регрессии является мощным инструментом для бинарной классификации, обеспечивая простоту в интерпретации и применении. Однако для достижения лучшей производительности требуется тщательный выбор признаков и проверка предположений модели.

- Логистическая регрессия — это статистический метод, используемый для бинарной классификации. Он предсказывает вероятность принадлежности объекта к определенному классу на основе входных признаков.
- Логистическая регрессия использует логистическую функцию (сигмоиду), чтобы преобразовать линейную комбинацию входных признаков в вероятность.
  - Модель логистической регрессии:
$$
\hat y = \sigma (Xw).
$$
  - Сигмоида меняется в пределах от 0 до 1 и имеет вид:
$$
\sigma(x) = \frac{1}{1+e^{-x}}.
$$
-- Функция потерь log-loss:
$$
L = -\frac{1}{\ell}\sum_{i = 1}^{\ell}(y_i\log(\hat y_i) + (1 - y_i)\log(1 - \hat y_i)),
$$
где $\ell$ - количество объектов.
-- Регуляризация вводится таким же образом, как это было в случае линейной регрессии. Например, функция потерь для $L$-$2$ регуляризации выглядит так:
$$
\bar{L}(X, w) = L(X, w) + \frac{1}{2}\lambda\|w\|^2_2.
$$
- Коэффициенты модели алгоритм находит с помощью метода максимального правдоподобия, который максимизирует вероятность наблюдаемых данных, исходя из модели.
- Классификация производится путем установки порога (например, 0.5) для вероятностей. Если предсказанная вероятность превышает порог, объект классифицируется в один класс, иначе — в другой.
- Логистическая регрессия используется в различных областях, например:
  - Медицина (для диагностики болезней);
  - Финансовые услуги (для оценки кредитного риска);
  - Маркетинг (для прогноза успеха рекламных кампаний).
- Преимущества:
  - Простота и интерпретируемость модели.
  - Быстрая и эффективная при малом количестве признаков.
  - Легко адаптируется для многоклассовой классификации с помощью методов, таких как "один против всех".
- Недостатки:
  - Предположение о линейности отношений в логарифмической шкале.
  - Неэффективна при наличии сложных нелинейных зависимостей без дополнительной обработки (например, полиномиальные признаки).
  - Чувствительность к мультиколлинеарности (высокой корреляции между независимыми переменными).

<!-- #endregion -->



<!-- #region id="separate-gateway" -->
## Метод ближайших соседей

Метод ближайших соседей (k-NN) является мощным инструментом для классификации и регрессии, однако его эффективность и точность зависят от правильного выбора параметров и методов обработки данных. Для многих задач может потребоваться предварительная обработка данных и оптимизация для достижения наилучших результатов.

- Для классификации нового объекта алгоритм k-NN ищет k ближайших к нему соседей в обучающей выборке, основываясь на заданной метрике расстояния.
- Класс нового объекта определяется по большинству голосов его ближайших соседей (например, класс, который чаще всего встречается среди соседей).
- Наиболее распространенными метриками расстояний являются:
  - Евклидово расстояние: 
$$d(p, q) = \sqrt{\sum_{i=1}^{n}(p_i - q_i)^2}$$    
  - Манхэттенское расстояние: 
$$d(p, q) = \sum_{i=1}^{n}|p_i - q_i|$$
  - Расстояние Минковского: 
$$d(p, q) = \left(\sum_{i=1}^{n}|p_i - q_i|^r\right)^{1/r}$$
где $r$ — параметр, определяющий тип расстояния).
- Параметр k (количество соседей) является критически важным для работы алгоритма:
  - Небольшие значения k могут приводить к переобучению (алгоритм очень чувствителен к шуму).
  - Большие значения k могут приводить к недообучению (общее усреднение данных).
- Новый объект классифицируется на основе классов его ближайших соседей. Каждому соседу присваивается вес по частоте его класса, и выбирается класс с наибольшим голосом.
- Взвешенные методы могут использоваться для улучшения точности классификации, где соседи, находящиеся ближе, могут иметь больший вес.
- Метод k-NN демонстрирует снижение эффективности с увеличением числа измерений, что называется "проклятием размерности". Это связано с тем, что расстояния между точками становятся менее различимыми в высоких дименсиях.
- Метод k-NN широко используется в:
  - Распознавании образов (например, в задачах компьютерного зрения);
  - Рекомендательных системах;
  - Медицинской диагностике;
  - Классификации текстов и многом другом.
- Преимущества:
  - Простота реализации и понимания.
  - Нет необходимости в обучении (алгоритм использует все доступные данные).
  - Гибкость в использовании разных метрик расстояний.
- Недостатки:
  - Высокая вычислительная сложность (особенно на больших объемах данных).
  - Чувствительность к выбору k и метрикам расстояния.
  - Проблема проклятия размерности.
<!-- #endregion -->

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def plot_decision_regions(features, target, model, ax):
    first = np.linspace(features[:, 0].min() - 0.5, features[:, 0].max() + 0.5, 160)
    second = np.linspace(features[:, 1].min() - 0.5, features[:, 1].max() + 0.5, 160)
    xx, yy = np.meshgrid(first, second)
    labels = model.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, labels, levels=[-0.5, 0.5, 1.5], cmap='coolwarm', alpha=0.25)
    colors = ListedColormap(['tab:blue', 'tab:red'])
    ax.scatter(*features.T, c=target, cmap=colors, vmin=0, vmax=1, s=24, edgecolors='black', linewidths=0.3)
    ax.set(xlabel='Первый признак', ylabel='Второй признак')
```

<!-- #region id="union-darwin" -->
## Практика
<!-- #endregion -->

<!-- #region id="abroad-hamburg" -->
Рассмотрим свойства логистической регрессии и метода ближайших соседей на примере классического набора данных ["Ирисы Фишера"](https://ru.wikipedia.org/wiki/Ирисы_Фишера). Этот набор состоит из 150 наблюдений, каждое из которых представляет собой четыре измерения: длина наружной доли околоцветника (`sepal length`), ширина наружной доли околоцветника (`sepal width`), длина внутренней доли околоцветника (`petal length`), ширина внутренней доли околоцветника (`petal width`). Каждое наблюдение относится к одному из трёх классов ириса: `setosa`, `versicolor` или `virginica`. Задача состоит в том, чтобы по измерениям предсказать класс цветка.

<img src="./img/iris.png" alt="drawing" width="800"/>
<!-- #endregion -->

```python
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)

data = iris['data']
y = iris['target'].values
```

```python
data.head()
```

```python
y[:5]
```

<!-- #region id="velvet-macintosh" -->
### Задание 1.

Перейдём к задаче бинарной классификации: будем предсказывать принадлежность цветка к виду `versicolor` против принадлежности ко всем прочим видам. Перекодируйте зависимую переменную так, чтобы цветки вида `versicolor` (y=1) имели метку 1, а прочих видов – метку 0.
<!-- #endregion -->

```python
# 1 — versicolor, 0 — setosa или virginica
y = (y == 1).astype(int)
print('Распределение классов:', np.bincount(y))
```

<!-- #region id="imported-symphony" -->
### Задание 2.

Будем работать с двумя признаками: `sepal length (cm)` и `sepal width (cm)`. Построим диаграмму рассеяния по тренировочной выборке и убедитесь, что данные линейно не разделимы.
<!-- #endregion -->

```python
X = data[['sepal length (cm)', 'sepal width (cm)']].values
print('Форма X:', X.shape)
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=123, stratify=y
)
```

<!-- #region id="a705849e-fc58-416b-9e70-3b7bf9644036" -->
Приведем значения всех входных признаков к одному масштабу. Для этого применим функцию `StandardScaler`. Это преобразование приводит значения каждого признака к нулевому среднему и единичной дисперсии:

$$
X_{new} = \frac{X - \mu}{\sigma}
$$

где, $\mu$ - среднее значение признака

$\sigma$ - стандартное отклонение значений признака
<!-- #endregion -->

```python
ss = StandardScaler()
X_train_ss = ss.fit_transform(X_train)
X_test_ss = ss.transform(X_test)
```

```python
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
for label, name in [(0, 'Другие виды'), (1, 'Versicolor')]:
    ax.scatter(*X_train_ss[y_train == label].T, label=name)
ax.set(xlabel='Стандартизованная длина чашелистика', ylabel='Стандартизованная ширина чашелистика')
ax.legend()
plt.show()
```

<!-- #region id="nominated-nightmare" -->
### Задание 3.

Сравним качество для KNN и логрега.
<!-- #endregion -->

```python
knn = KNeighborsClassifier(n_neighbors=5)
logreg = LogisticRegression(max_iter=1000)
```

<!-- #region id="cb6f9b02-3f7f-4118-bf07-19b64a12af90" -->
#### Обучение
<!-- #endregion -->

```python
knn.fit(X_train_ss, y_train)
logreg.fit(X_train_ss, y_train)
```

```python
assert knn.n_features_in_ == logreg.n_features_in_ == X_train_ss.shape[1]
```

<!-- #region id="d3e6625e-dbce-4798-9369-66e56165f8cf" -->
#### Прогноз метки класса
<!-- #endregion -->

```python
y_test_pred_knn = knn.predict(X_test_ss)
y_test_pred_logreg = logreg.predict(X_test_ss)
```

```python
y_test_pred_knn[:5]
```

```python
y_test_pred_logreg[:5]
```

<!-- #region id="aa87f46c-c6b4-46c3-822e-9fa4477695b6" -->
#### Прогноз вероятности класса
<!-- #endregion -->

```python
# Выбираем вероятность класса 1 (versicolor)
y_test_proba_knn = knn.predict_proba(X_test_ss)[:, 1]
y_test_proba_logreg = logreg.predict_proba(X_test_ss)[:, 1]
```

```python
y_test_proba_knn[:5]
```

```python
y_test_proba_logreg[:5]
```

<!-- #region id="c03f07c6-7fe2-4d10-9a56-bd657d373f3a" -->
#### Метрика качества
<!-- #endregion -->

```python
knn_accuracy = accuracy_score(y_test, y_test_pred_knn)
logreg_accuracy = accuracy_score(y_test, y_test_pred_logreg)
print(f'KNN accuracy: {knn_accuracy:.4f}')
print(f'LogReg accuracy: {logreg_accuracy:.4f}')
```

<!-- #region id="945470c3-3cee-440b-b2df-b152e0626621" -->
#### Строим разделяющую поверхность
<!-- #endregion -->

```python
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
plot_decision_regions(X_train_ss, y_train, knn, ax)
ax.set_title('Разделяющая поверхность kNN')
plt.show()
```

```python
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
plot_decision_regions(X_train_ss, y_train, logreg, ax)
ax.set_title('Разделяющая поверхность логистической регрессии')
plt.show()
```

<!-- #region id="unsigned-petite" -->
Теперь изучим свойства каждого классификатора по-отдельности. Начнём с логистической регрессии.
<!-- #endregion -->

<!-- #region id="unsigned-petite" -->
На этих двух признаках точки классов перекрываются. kNN строит локальную
границу, а логистическая регрессия — прямую.

### Задание 4.

Обучите три различные логистические регрессии с разным параметром регуляризации $C$.
<!-- #endregion -->

```python
logreg_1 = LogisticRegression(C=0.01, max_iter=1000)
logreg_2 = LogisticRegression(C=0.05, max_iter=1000)
logreg_3 = LogisticRegression(C=10, max_iter=1000)
```

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
for ax, model in zip(axes, [logreg_1, logreg_2, logreg_3]):
    model.fit(X_train_ss, y_train)
    value = model.get_params()['C']
    score = model.score(X_test_ss, y_test)
    plot_decision_regions(X_train_ss, y_train, model, ax)
    ax.set_title(f'C={value}, accuracy={score:.3f}')
    print(f'C={value}: accuracy={score:.3f}')
plt.show()
```

<!-- #region id="handy-bolivia" -->
Перейдём к KNN.
<!-- #endregion -->

<!-- #region id="handy-bolivia" -->
### Задание 5.

Обучите три KNN с разным числом соседей.
<!-- #endregion -->

```python
knn_1 = KNeighborsClassifier(n_neighbors=1)
knn_2 = KNeighborsClassifier(n_neighbors=5)
knn_3 = KNeighborsClassifier(n_neighbors=50)
```

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
for ax, model in zip(axes, [knn_1, knn_2, knn_3]):
    model.fit(X_train_ss, y_train)
    value = model.get_params()['n_neighbors']
    score = model.score(X_test_ss, y_test)
    plot_decision_regions(X_train_ss, y_train, model, ax)
    ax.set_title(f'n_neighbors={value}, accuracy={score:.3f}')
    print(f'n_neighbors={value}: accuracy={score:.3f}')
plt.show()
```

<!-- #region id="b947e7eb-22fb-4287-87a7-e0a9093050a0" -->
#### Дополнительные задания
<!-- #endregion -->

<!-- #region id="b947e7eb-22fb-4287-87a7-e0a9093050a0" -->
1. Зачем мы используем `StandardScaler`? 
Что будет, если один из входных признаков умножить на 10^6?
<!-- #endregion -->

```python
# Сохраняем исходное разбиение, чтобы сравнить только влияние масштаба.
X_train_stretched = X_train * [1_000_000, 1]
X_test_stretched = X_test * [1_000_000, 1]
raw_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train_stretched, y_train)
stretched_scaler = StandardScaler().fit(X_train_stretched)
scaled_knn = KNeighborsClassifier(n_neighbors=5).fit(
    stretched_scaler.transform(X_train_stretched), y_train
)
print(f'Без стандартизации: {raw_knn.score(X_test_stretched, y_test):.3f}')
print(f'После стандартизации: {scaled_knn.score(stretched_scaler.transform(X_test_stretched), y_test):.3f}')
np.testing.assert_allclose(stretched_scaler.transform(X_train_stretched), X_train_ss)
```

При умножении одного признака на $10^6$ его вклад начинает доминировать
в евклидовых расстояниях. Стандартизация, рассчитанная на обучающей выборке,
восстанавливает исходный масштаб преобразованных признаков.

2. Найдите оптимальное значение для параметра регуляризации $C$ логистической регрессии

```python
from sklearn.pipeline import make_pipeline

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
logreg_grid = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    {'logisticregression__C': np.logspace(-3, 3, 25)},
    scoring='accuracy', cv=cv
)
logreg_grid.fit(X_train, y_train)
print('Лучшее C:', logreg_grid.best_params_['logisticregression__C'])
print('Средняя CV accuracy:', round(logreg_grid.best_score_, 4))
print('Test accuracy:', round(logreg_grid.score(X_test, y_test), 4))
```

3. Найдите оптимальное количество соседей $K$ в методе ближайших соседей

```python
knn_grid = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsClassifier()),
    {'kneighborsclassifier__n_neighbors': range(1, 51)},
    scoring='accuracy', cv=cv
)
knn_grid.fit(X_train, y_train)
print('Лучшее K:', knn_grid.best_params_['kneighborsclassifier__n_neighbors'])
print('Средняя CV accuracy:', round(knn_grid.best_score_, 4))
print('Test accuracy:', round(knn_grid.score(X_test, y_test), 4))
```

<!-- #region id="110c7923-494d-4aac-b9de-5cf7a7800efa" -->
## Нелинейные поверхности
<!-- #endregion -->

```python
from sklearn.datasets import make_circles

# Фиксируем random_state для воспроизводимости эксперимента
X, y = make_circles(n_samples=200, shuffle=True, noise=0.1,
                    factor=0.1, random_state=42)
```

```python
plt.figure(figsize=(7, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='black')
plt.title('Два концентрических класса')
plt.show()
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=123, stratify=y
)
```

```python
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)
circle_accuracy_linear = logreg.score(X_test, y_test)
knn_original = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
circle_accuracy_knn_original = knn_original.score(X_test, y_test)
print(f'Accuracy логистической регрессии без нового признака: {circle_accuracy_linear:.3f}')
```

```python
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
plot_decision_regions(X_train, y_train, logreg, ax)
ax.set_title('Логистическая регрессия: линейная граница')
plt.show()
```

<!-- #region id="e67aaaf9-74d4-40d4-b6ac-ea2475b04c3e" -->
### Добавим новый признак

$$
X_3 = X_1^{2} + X_2^{2}
$$
<!-- #endregion -->

```python
X1 = X[:, 0]
X2 = X[:, 1]
X3 = X1**2 + X2**2
X_new = np.c_[X1, X2, X3]
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_new, y, test_size=0.3, random_state=123, stratify=y
)
```

#### Логистическая регрессия

```python
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)
circle_accuracy_radial = logreg.score(X_test, y_test)
print(f'Accuracy логистической регрессии с новым признаком: {circle_accuracy_radial:.3f}')
```

```python
x0, x1 = np.meshgrid(np.arange(-1.5, 1.5, 0.02), np.arange(-1.5, 1.5, 0.02))
xx0, xx1 = x0.ravel(), x1.ravel()
X_grid = np.c_[xx0, xx1, xx0**2 + xx1**2]

y_pred = logreg.predict(X_grid).reshape(x0.shape)
plt.figure(figsize=(8, 6))
plt.contourf(x0, x1, y_pred, levels=[-0.5, 0.5, 1.5], cmap=plt.cm.coolwarm, alpha=0.3)
plt.scatter(X[y==0, 0], X[y==0, 1], c='b', s=18, label='0')
plt.scatter(X[y==1, 0], X[y==1, 1], c='r', s=18, label='1')
plt.legend()
plt.title('Логистическая регрессия с признаком радиуса²')
plt.show()
```

```python
proba = logreg.predict_proba(X_grid)[:, 1].reshape(x0.shape)
plt.figure(figsize=(8, 6))
plt.contourf(x0, x1, proba, levels=20, cmap=plt.cm.coolwarm, alpha=0.6)
plt.colorbar(label='P(класс 1)')
plt.scatter(X[:, 0], X[:, 1], c='black', s=12)
plt.title('Вероятности логистической регрессии')
plt.show()
```

<!-- #region id="865ba706-6577-4caa-ba93-dc2af360e506" -->
#### Метод ближайших соседей

<!-- #endregion -->

<!-- #region id="25256879-30be-447a-9e8b-10f5298529ec" -->
### Задание 6. Реализуйте аналогичные вычисления для метода ближайших соседей
<!-- #endregion -->

```python
knn_circles = KNeighborsClassifier(n_neighbors=5)
knn_circles.fit(X_train, y_train)
print(f'Accuracy kNN без нового признака: {circle_accuracy_knn_original:.3f}')
print(f'Accuracy kNN с новым признаком: {knn_circles.score(X_test, y_test):.3f}')

# Используем ту же сетку и такое же преобразование радиуса
knn_pred = knn_circles.predict(X_grid).reshape(x0.shape)
knn_proba = knn_circles.predict_proba(X_grid)[:, 1].reshape(x0.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].contourf(x0, x1, knn_pred, levels=[-0.5, 0.5, 1.5],
                 cmap=plt.cm.coolwarm, alpha=0.35)
axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=18, edgecolors='black')
axes[0].set_title('kNN: граница решений')

cp = axes[1].contourf(x0, x1, knn_proba, levels=np.linspace(0, 1, 11),
                      cmap=plt.cm.coolwarm, alpha=0.6)
axes[1].scatter(X[:, 0], X[:, 1], c='black', s=12)
axes[1].set_title('kNN: вероятность класса 1')
fig.colorbar(cp, ax=axes[1])
plt.tight_layout()
plt.show()
```

После добавления $x_1^2+x_2^2$ accuracy логистической регрессии на
кольцах выросла с 0,483 до 1,000, поскольку модель получила признак
расстояния до центра. kNN строит нелинейную границу уже в исходных
координатах. Напечатанные значения accuracy сравнивают оба набора признаков
на одних и тех же тестовых объектах.
