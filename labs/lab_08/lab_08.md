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

<!-- #region id="rZOA7MoXtA-e" -->
# Кластеризация

**Цель работы:** получение практических навыков использования методов кластеризации.

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 04.12.2026

Жесткий дедлайн (50 баллов): 11.12.2026
<!-- #endregion -->

<!-- #region id="rZOA7MoXtA-e" -->
## Задание 1. Кластеризация исполнителей по жанрам
<!-- #endregion -->

<!-- #region id="kabxpe1rpmPc" -->
В этом задании необходимо кластеризовать исполнителей по жанрам на основе данных о прослушивании.

В файле music_listening.csv по строкам стоят пользователи, а по столбцам - исполнители.

Для каждой пары (пользователь,исполнитель) в таблице стоит число - доля (процент) прослушивания этого исполнителя выбранным пользователем.
<!-- #endregion -->

<!-- #region id="wF3gCvLCtYyv" -->
### Импорт библиотек, загрузка данных
<!-- #endregion -->

```python
import numpy as np
import pandas as pd
```

```python
ratings = pd.read_csv('music_listening.csv', low_memory=False)
```

```python
ratings.head()
```

<!-- #region id="pHTPXIEvp_9f" -->
Транспонируем матрицу ratings, чтобы по строкам стояли исполнители.
<!-- #endregion -->

```python
ratings = ratings.T
ratings.head()
```

<!-- #region id="B9tfrtCoqFbQ" -->
Удалите строку под названием `user`.
<!-- #endregion -->

```python
ratings = ratings.drop(index='user')
ratings.head()
```

<!-- #region id="eKZfzlnMBO-M" -->
Сколько строк осталось в матрице ratings?
<!-- #endregion -->

```python
print('Количество строк:', ratings.shape[0])
```

<!-- #region id="rxxnjpNVqJYN" -->
Заполните пропуски нулями.
<!-- #endregion -->

```python
# В исходном CSV часть единичных долей записана с десятичной запятой («1,000»).
ratings = ratings.replace(',', '.', regex=True).astype(float).fillna(0)
print('Количество пропусков:', ratings.isna().sum().sum())
```

<!-- #region id="j3ca2KiJqL9J" -->
Нормализуйте данные при помощи `normalize`.
<!-- #endregion -->

```python
from sklearn.preprocessing import normalize

normalized_ratings = normalize(ratings)
normalized_ratings.shape
```

<!-- #region id="Ne6bESslqUXp" -->
Примените KMeans с 5ю кластерами на преобразованной матрице (сделайте fit, а затем вычислите кластеры при помощи predict).
<!-- #endregion -->

```python
from sklearn.cluster import KMeans

model = KMeans(n_clusters=5, random_state=42, n_init=10)
model.fit(normalized_ratings)
labels = model.predict(normalized_ratings)
print(pd.Series(labels).value_counts().sort_index())
```

<!-- #region id="uZk0MMMUqiYM" -->
Выведите на экран центры кластеров (центроиды)
<!-- #endregion -->

```python
centroids = model.cluster_centers_
display(pd.DataFrame(centroids))
print('Размерность:', centroids.shape)
```

<!-- #region id="9eFLNiA_CRFq" -->
Для каждого кластера найдем топ-10 исполнителей, наиболее близких к центроидам соотвествующего кластера.

Схожесть исполнителей будем считать по косинусной мере (spatial.distance.cosine).
<!-- #endregion -->

<!-- #region id="9eFLNiA_CRFq" -->
Вычислите расстояние между "the beatles" и "coldplay". Ответ округлите до сотых.
<!-- #endregion -->

```python
from scipy import spatial

beatles = normalized_ratings[ratings.index.get_loc('the beatles')]
coldplay = normalized_ratings[ratings.index.get_loc('coldplay')]
distance = spatial.distance.cosine(beatles, coldplay)
print(f'Косинусное расстояние: {distance:.2f}')
```

<!-- #region id="BM3k07IRqnhF" -->
Ниже приведена функция, принимающая на вход:
* np.array points - все точки кластера
* pt - центроид кластера
* K = 10 - число
Функция возвращает K индексов объектов (строк в массиве points), ближайших к центроиду.
<!-- #endregion -->

```python
def pClosest(points, pt, K=10):
    distances = spatial.distance.cdist(points, pt[None, :], metric='cosine').ravel()
    valid = np.flatnonzero(np.isfinite(distances))
    closest = np.argsort(distances[valid], kind='stable')[:K]
    return valid[closest]
```

<!-- #region id="JPE-V0c9B_AC" -->
Примените функцию pClosest (или придумайте свой подход) и выведите для каждого кластера названия топ-10 исполнителей, ближайших к центроиду.
<!-- #endregion -->

```python
top_artists = {}
for cluster in range(5):
    indices = np.flatnonzero(labels == cluster)
    closest = pClosest(normalized_ratings[indices], centroids[cluster], K=10)
    artists = ratings.index[indices[closest]].tolist()
    top_artists[cluster] = artists
    print(f'Кластер {cluster}: {", ".join(artists)}')
```

<!-- #region id="fk8TRHInqv_j" -->
Проинтерпретируйте результат. Что можно сказать о смысле кластеров?
<!-- #endregion -->

Среди ближайших к центрам исполнителей Nas, Jay-Z и Kanye West попали
в общую группу, как и The Beatles, The Rolling Stones и Led Zeppelin.
Первую группу можно связать с хип-хопом, вторую — с классическим роком.
В группе классического рока есть и Miles Davis. Такое соседство объясняется
сходством профилей слушателей. Жанровых меток в таблице нет.

<!-- #region id="INk3CCWLa-ZJ" -->
## Задание 2. Сравнение алгоритмов кластеризации

Попробуйте разные методы для поиска кластеров.
Не забудьте измерить время работы работы каждого метода.
<!-- #endregion -->

```python
from matplotlib import pyplot as plt
from sklearn.datasets import make_moons

data = make_moons(n_samples=100, noise=0.1, random_state=42)
X = data[0]
y = data[1]

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title('Исходные данные')
plt.show()
```

Сравним разбиения по Adjusted Rand Index (ARI). Значение 1 означает совпадение
с эталоном с точностью до перестановки меток, значение около 0 соответствует
случайному разбиению. Эталонные метки используются для оценки перебора.
Полученные оценки относятся к этому набору данных. Отдельно измеряем время
одного вызова `fit_predict` и всего перебора.

```python
from time import perf_counter
from sklearn.metrics import adjusted_rand_score

results = []

def evaluate(estimator):
    start = perf_counter()
    predicted = estimator.fit_predict(X)
    elapsed = perf_counter() - start
    return predicted, adjusted_rand_score(y, predicted), elapsed

def show_clusters(predicted, title):
    plt.figure(figsize=(6, 4))
    plt.scatter(X[:, 0], X[:, 1], c=predicted, cmap='viridis')
    plt.title(title)
    plt.show()

def record(method, params, predicted, score, elapsed, search_time):
    results.append({
        'Метод': method, 'Параметры': params, 'ARI': score,
        'Время, мс': elapsed * 1000, 'Подбор, мс': search_time * 1000,
        'Кластеры': len(set(predicted) - {-1}),
        'Шум': int(np.sum(predicted == -1))
    })
    print(f'{method}: {params}; ARI={score:.4f}; время={elapsed * 1000:.3f} мс')
    show_clusters(predicted, method)
```

<!-- #region id="E8Aj-5rMbv19" -->
### KMeans.

Попробуйте найти кластеры при помощи KMeans
<!-- #endregion -->

```python
pred_kmeans, ari_kmeans, time_kmeans = evaluate(
    KMeans(n_clusters=2, random_state=42, n_init=10)
)
record('KMeans', 'n_clusters=2', pred_kmeans, ari_kmeans, time_kmeans, 0)
```

<!-- #region id="KQCV8we8b1OD" -->
### DBSCAN

Подберите $\varepsilon$ и min_samples в DBSCAN, чтобы наилучшим образом найти кластеры.
Ищите гиперпараметры из диапазонов:
* eps in [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]
* min_samples in [4, 5, 6, 7]
<!-- #endregion -->

```python
from sklearn.cluster import DBSCAN

best_dbscan = None
trials_dbscan = []
start_search = perf_counter()
for eps in [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]:
    for min_samples in [4, 5, 6, 7]:
        pred, score, elapsed = evaluate(DBSCAN(eps=eps, min_samples=min_samples))
        trials_dbscan.append({'eps': eps, 'min_samples': min_samples, 'ARI': score,
                              'Время, мс': elapsed * 1000})
        if best_dbscan is None or score > best_dbscan[0]:
            best_dbscan = (score, elapsed, pred, eps, min_samples)
search_dbscan = perf_counter() - start_search

ari_dbscan, time_dbscan, pred_dbscan, best_eps, best_min_samples = best_dbscan
print(pd.DataFrame(trials_dbscan).sort_values('ARI', ascending=False).to_string(index=False))
record('DBSCAN', f'eps={best_eps}, min_samples={best_min_samples}',
       pred_dbscan, ari_dbscan, time_dbscan, search_dbscan)
```

<!-- #region id="gVT2XXpXb7iY" -->
### Иерархическая кластеризация

Используйте иерархическую кластеризацию для поиска кластеров.
Задайте в методе 2 кластера.
Подберите гиперпараметр linkage из списка ['ward', 'complete', 'average', 'single'], дающий наилучший результат.
<!-- #endregion -->

```python
from sklearn.cluster import AgglomerativeClustering

best_hier = None
trials_hier = []
start_search = perf_counter()
for linkage in ['ward', 'complete', 'average', 'single']:
    pred, score, elapsed = evaluate(
        AgglomerativeClustering(n_clusters=2, linkage=linkage)
    )
    trials_hier.append({'linkage': linkage, 'ARI': score, 'Время, мс': elapsed * 1000})
    if best_hier is None or score > best_hier[0]:
        best_hier = (score, elapsed, pred, linkage)
search_hier = perf_counter() - start_search

ari_hier, time_hier, pred_hier, best_linkage = best_hier
print(pd.DataFrame(trials_hier).sort_values('ARI', ascending=False).to_string(index=False))
record('AgglomerativeClustering', f'linkage={best_linkage}',
       pred_hier, ari_hier, time_hier, search_hier)
```

<!-- #region id="JpBvTJi1b_16" -->
## Спектральная кластеризация

Попробуйте найти кластеры при помощи спектральной кластеризации.
Задайте 2 кластера, affinity='nearest_neighbors'.
Подберите гиперпараметр n_neighbors из диапазона [1,2,...,19], чтобы добиться наилучшего результата.
<!-- #endregion -->

```python
from sklearn.cluster import SpectralClustering
import warnings

best_spectral = None
trials_spectral = []
start_search = perf_counter()
for n_neighbors in range(1, 20):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pred, score, elapsed = evaluate(SpectralClustering(
            n_clusters=2, affinity='nearest_neighbors',
            n_neighbors=n_neighbors, random_state=42
        ))
    disconnected = any('not fully connected' in str(w.message) for w in caught)
    trials_spectral.append({'n_neighbors': n_neighbors, 'ARI': score,
                            'Время, мс': elapsed * 1000,
                            'Несвязный граф': disconnected})
    if best_spectral is None or score > best_spectral[0]:
        best_spectral = (score, elapsed, pred, n_neighbors)
search_spectral = perf_counter() - start_search

ari_spectral, time_spectral, pred_spectral, best_neighbors = best_spectral
print(pd.DataFrame(trials_spectral).sort_values('ARI', ascending=False).to_string(index=False))
record('SpectralClustering', f'n_neighbors={best_neighbors}',
       pred_spectral, ari_spectral, time_spectral, search_spectral)
```

<!-- #region id="7e-_7M4PcID8" -->
## Выводы

Сделайте выводы: какой метод сработал лучше других? какой метод сработал быстрее? есть ли метод, наилучший и по качеству, и по времени одновременно?
<!-- #endregion -->

Для сравнения быстродействия повторно запустим каждый метод с выбранными
параметрами 20 раз и возьмём медиану времени обучения и получения меток.
В это время не входят перебор параметров и визуализация.

```python
from sklearn.base import clone

estimators = {
    'KMeans': KMeans(n_clusters=2, random_state=42, n_init=10),
    'DBSCAN': DBSCAN(eps=best_eps, min_samples=best_min_samples),
    'AgglomerativeClustering': AgglomerativeClustering(n_clusters=2, linkage=best_linkage),
    'SpectralClustering': SpectralClustering(n_clusters=2, affinity='nearest_neighbors',
                                            n_neighbors=best_neighbors, random_state=42)
}
summary = pd.DataFrame(results)
median_times = {}
for name, estimator in estimators.items():
    times = []
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Graph is not fully connected.*')
        for _ in range(20):
            fresh = clone(estimator)
            start = perf_counter()
            fresh.fit_predict(X)
            times.append((perf_counter() - start) * 1000)
    median_times[name] = np.median(times)
summary['Медиана, мс'] = summary['Метод'].map(median_times)
display(summary.round(4))
```

```python
best_quality = summary['ARI'].max()
best_methods = summary.loc[np.isclose(summary['ARI'], best_quality), 'Метод'].tolist()
fastest = summary.loc[summary['Медиана, мс'].idxmin(), 'Метод']
print(f'Лучшее качество (ARI={best_quality:.4f}): {", ".join(best_methods)}')
print(f'Самый быстрый метод: {fastest}')
if fastest in best_methods:
    print(f'{fastest} одновременно входит в число лучших по качеству и является самым быстрым.')
else:
    print('Метода, одновременно лучшего по обоим показателям, в этом эксперименте нет.')
```

Два полумесяца имеют изогнутую форму. KMeans строит группы вокруг центров,
DBSCAN учитывает плотность, иерархическая кластеризация использует расстояния
между группами, а спектральная — связи в графе. При заданных параметрах
DBSCAN и иерархическая кластеризация с single linkage восстановили обе группы
целиком (ARI = 1). Время работы зависит от среды выполнения и оценивается
заново при запуске.
