---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.5
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

<!-- #region id="7247b8d4" -->
# Лабораторная работа 2. Пакет Matplotlib

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 09.10.2026

Жесткий дедлайн (50 баллов): 16.10.2026


Оценка за каждое задание указана в комментариях перед заданием.

Задание выполняется самостоятельно, в противном случае все причастные получат 0 баллов :)
Если вы нашли решение любого из заданий (или его части) в открытом источнике, необходимо указать ссылку на этот источник в отдельном блоке в конце своей работы.
В противном случае **работа также будет оценена в 0 баллов**.
<!-- #endregion -->

### Задание 1 (1 балл)

Сгенерируйте массив нормально распределенных значений размерности 2 из 100 точек (выберите среднее значение $\mu$ и среднее квадратическое отклонение $\sigma$ по своему выбору).
Проверьте [правило трех сигм](https://ru.wikipedia.org/wiki/%D0%A1%D1%80%D0%B5%D0%B4%D0%BD%D0%B5%D0%BA%D0%B2%D0%B0%D0%B4%D1%80%D0%B0%D1%82%D0%B8%D1%87%D0%B5%D1%81%D0%BA%D0%BE%D0%B5_%D0%BE%D1%82%D0%BA%D0%BB%D0%BE%D0%BD%D0%B5%D0%BD%D0%B8%D0%B5#%D0%9F%D1%80%D0%B0%D0%B2%D0%B8%D0%BB%D0%BE_%D1%82%D1%80%D1%91%D1%85_%D1%81%D0%B8%D0%B3%D0%BC): нарисуйте окружность с центром в точке $\mu$ с таким радиусом, чтобы на нее приходилось 0,99 всех точек, а также окружность радиусом 3 сигмы.
Выделите точку $\mu$ отдельным цветом.

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

rng = np.random.default_rng(42)
mu, sigma = 1, 1
points = rng.normal(mu, sigma, size=(100, 2))
distances = np.linalg.norm(points - mu, axis=1)
radius_99 = np.sort(distances)[98]

fig, ax = plt.subplots(figsize=(8, 8), layout='constrained')
ax.scatter(*points.T, label='Точки выборки')
ax.scatter(mu, mu, color='black', label='Среднее')
ax.add_patch(Circle((mu, mu), radius_99, fill=False, color='tab:red', label='99% выборки'))
ax.add_patch(Circle((mu, mu), 3 * sigma, fill=False, color='tab:green', label='Радиус 3σ'))
ax.set(xlabel='X', ylabel='Y', aspect='equal')
ax.legend()
plt.show()
print(f'Доля внутри эмпирического радиуса {radius_99:.2f}: {(distances <= radius_99).mean():.0%}')
print(f'Доля внутри радиуса 3σ: {(distances <= 3 * sigma).mean():.0%}')
print(f'Теоретическая доля для двумерного случая: {1 - np.exp(-9 / 2):.2%}')
```

Для двумерного независимого нормального распределения считаем долю точек в круге, заданном расстоянием от центра. Квадрат радиуса в единицах дисперсии имеет распределение $\chi^2_2$, поэтому доля внутри круга радиуса $3\sigma$ составляет $1-e^{-9/2}$.

## Задание 2 

Используйте вспомогательный график, чтобы нарисовать гистограммы с 10 сегментами для каждого измерения и построить график плотности вдоль гистограммы для данных из первого задания.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 300)
density = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

for ax, values, label in zip(axes, points.T, ['X', 'Y']):
    ax.hist(values, bins=10, density=True, edgecolor='black', label='Гистограмма')
    ax.plot(x, density, label='Нормальная плотность')
    ax.set(xlabel=label, ylabel='Плотность')
    ax.legend()

plt.show()
```

<!-- #region id="6e8398b0" -->

### Задание  3 

Загрузите набор данных ["Ирисы Фишера"](https://ru.wikipedia.org/wiki/Ирисы_Фишера). 
Создайте тепловую карту с корреляциями между признаками объектов, строки и столбцы которой должны быть подписаны названиями признаков. 
Важно использовать matplotlib. 
Прямая корреляция должна отображаться зеленым цветом, обратная &mdash; красным, а отсутствие корреляции &mdash; белым. 
Сделайте график достаточно крупным.

**Подсказка:** используйте `plt.xticks`, `plt.yticks`, `plt.imshow`, `plt.colorbar`


<!-- #endregion -->

```python
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

iris = pd.read_csv('iris.csv')
feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
correlations = iris[feature_names].corr()
cmap = LinearSegmentedColormap.from_list('correlations', ['red', 'white', 'green'], N=257)

fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
image = ax.imshow(correlations, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(feature_names)), feature_names, rotation=30, ha='right')
ax.set_yticks(range(len(feature_names)), feature_names)
ax.set_title('Корреляции признаков ириса')
for (row, col), value in np.ndenumerate(correlations.to_numpy()):
    ax.text(col, row, f'{value:.2f}', ha='center', va='center')
fig.colorbar(image, ax=ax)
plt.show()
```

## Задание 4

Cоздайте такую же тепловую карту, используя `seaborn.heatmap`

```python
import seaborn as sns

fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
sns.heatmap(correlations, annot=True, fmt='.2f', cmap=cmap, vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title('Корреляции признаков ириса')
plt.show()

pairs = correlations.where(np.triu(np.ones(correlations.shape, dtype=bool), k=1)).stack()
first, second = pairs.abs().idxmax()
print(f'Самая сильная связь: {first} и {second}, r = {pairs.loc[(first, second)]:.2f}.')
```
