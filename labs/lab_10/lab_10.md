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

<!-- #region id="view-in-github" colab_type="text" editable=true slideshow={"slide_type": ""} -->
## Ансамблевые методы в машинном обучении

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 18.12.2026

Жесткий дедлайн (50 баллов): 25.12.2026
<!-- #endregion -->

<!-- #region id="Km92zcbQ359V" editable=true slideshow={"slide_type": ""} -->
**Задание 1: Классификация лиц из набора данных Olivetti Faces с помощью алгоритмов градиентного бустинга** 

В этом задании необходимо применитьм несколько популярных алгоритмов градиентного бустинга - LightGBM, XGBoost и GradientBoosting из библиотеки scikit-learn для решения задачи классификации лиц из набора данных [Olivetti Faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html). 

Цель - определить, какому человеку принадлежит новое изображение лица, на основе обучения на размеченных данных.
<!-- #endregion -->

<!-- #region id="-XR0Lzn73som" editable=true slideshow={"slide_type": ""} -->
Шаги выполнения задания:

1. Загрузите набор данных Olivetti Faces с помощью функции `fetch_olivetti_faces()` из scikit-learn.
2. Разделите данные на обучающую и тестовую выборки с помощью `train_test_split()`.
3. Выполните предобработку изображений:
   - Преобразуйте изображения в вектора признаков (flatten)
   - Нормализуйте значения пикселей (разделите на 255)
4. Создайте и обучите модели градиентного бустинга:
   - LGBMClassifier
   - XGBClassifier
   - GradientBoostingClassifier
5. Оцените качество классификации каждой модели на тестовой выборке, используя метрику accuracy, отчет классификации и построение матрицы ошибок.
6. Сравните точность и время обучения разных алгоритмов. Определите, какой из них лучше подходит для данной задачи.
7. Сделайте выводы о сравнительной эффективности разных алгоритмов градиентного бустинга для классификации лиц.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 220} id="iLRV7yOEvcIo" outputId="4a20ddbf-fdaa-45d9-e1c7-7b0ff238f4aa" editable=true slideshow={"slide_type": ""}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show();
```

Подходы к сравнению моделей взяты из [лекции 13 «Ансамблевые методы в машинном обучении»](../../lectures/lecture_13/lecture_13.md). Для всех классификаторов используем одно стратифицированное разбиение 80/20. В обучении будет по 8 снимков каждого человека, в тесте по 2. При загрузке с помощью `fetch_olivetti_faces` значения уже лежат в диапазоне $[0,1]$, поэтому дополнительное деление на 255 уменьшило бы их ещё в 255 раз.

```python id="9FgnjFgUgs3m" editable=true slideshow={"slide_type": ""}
from time import perf_counter

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

pixels = pd.DataFrame(images.reshape(len(images), -1))
class_train, class_test, y_class_train, y_class_test = train_test_split(
    pixels, labels, test_size=0.2, random_state=42, stratify=labels
)
print(f'Обучение: {class_train.shape}, тест: {class_test.shape}')


def evaluate_classifiers(models):
    classes = np.unique(y_class_test)
    fig, axes = plt.subplots(
        1, len(models), figsize=(4 * len(models), 4), squeeze=False, layout='constrained'
    )
    predictions = {}
    for (name, model), ax in zip(models.items(), axes[0]):
        predicted = model.predict(class_test)
        predictions[name] = predicted
        print(f'{name}, accuracy = {accuracy_score(y_class_test, predicted):.4f}')
        print(classification_report(y_class_test, predicted, labels=classes, zero_division=0))
        ConfusionMatrixDisplay.from_predictions(
            y_class_test, predicted, labels=classes, ax=ax, cmap='Blues',
            include_values=False, colorbar=False,
            im_kw={'vmin': 0, 'vmax': np.bincount(y_class_test).max()}
        )
        ax.set(
            title=name, xlabel='Предсказанный класс', ylabel='Истинный класс',
            xticks=classes[::5], yticks=classes[::5]
        )
    plt.show()
    return pd.DataFrame(predictions)


boosting_params = dict(n_estimators=40, learning_rate=0.1, max_depth=3, random_state=42)
boosting_classifiers = {
    'LightGBM': LGBMClassifier(
        **boosting_params, max_bin=63, min_child_samples=5,
        colsample_bytree=0.25, n_jobs=1, verbosity=-1
    ),
    'XGBoost': XGBClassifier(
        **boosting_params, tree_method='hist', max_bin=63, colsample_bytree=0.25, n_jobs=1
    ),
    'GradientBoosting': GradientBoostingClassifier(**boosting_params, max_features=0.25)
}

fit_times = {}
for name, model in boosting_classifiers.items():
    start = perf_counter()
    model.fit(class_train, y_class_train)
    fit_times[name] = perf_counter() - start

boosting_predictions = evaluate_classifiers(boosting_classifiers)
boosting_results = pd.DataFrame({
    'Accuracy': boosting_predictions.apply(lambda predicted: accuracy_score(y_class_test, predicted)),
    'Обучение, с': fit_times
})
display(boosting_results.round(4))

fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout='constrained')
for ax, column in zip(axes, boosting_results):
    boosting_results[column].plot.barh(ax=ax, title=column)
axes[0].set_xlim(0, 1)
plt.show()

class_errors = pd.DataFrame(index=np.unique(y_class_test))
for name, predicted in boosting_predictions.items():
    missed_classes = y_class_test[predicted != y_class_test]
    class_errors[name] = np.bincount(missed_classes, minlength=len(class_errors))
total_errors = class_errors.sum(axis=1)
print('Классы с наибольшим числом ошибок у трёх моделей:')
print(class_errors.loc[total_errors == total_errors.max()].to_string())
```

**Вывод.** XGBoost распознал 68 из 80 снимков (85,00%) и дал лучшую точность среди трёх бустингов. LightGBM распознал 65 снимков (81,25%) и обучился примерно за 19 с против 41 с у XGBoost. Если важнее скорость обучения, этот результат говорит в пользу LightGBM. Классический GradientBoosting распознал 53 снимка (66,25%) и обучался дольше всех, около 199 с. На обоих тестовых снимках класса 16 ошиблись все три модели.

<!-- #region id="Pme9_0Ee2r49" editable=true slideshow={"slide_type": ""} -->
**Задание 2: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов [VotingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html)**

- В этом задании необходимо применить ансамблевый метод классификации VotingClassifier из библиотеки scikit-learn для решения задачи распознавания лиц из набора данных [Olivetti Faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).
- VotingClassifier объединяет предсказания нескольких базовых классификаторов путем голосования, что позволяет улучшить качество классификации по сравнению с отдельными моделями
- Необходимо использовать несколько "слабых" классификаторов, таких как LogisticRegression, DecisionTreeClassifier и KNeighborsClassifier, NaiveBayes, объединив их в ансамбль с помощью VotingClassifier.
- Не забудьте предварительно обработать изображения перед подачей в модели:
  - Преобразовать изображения в вектора признаков (flatten)
  - Нормализовать значения пикселей (разделить на 255)
- После обучения, оцените качество классификации каждой модели на тестовой выборке, используя метрику accuracy, отчет классификации и построение матрицы ошибок.
- Сравните точность ансамбля с отдельными базовыми моделями и оцените эффект от их комбинирования.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 220} id="v7qv_oR7zxW3" outputId="cca0fc55-64b2-43bb-ab01-266ea5fb7236" editable=true slideshow={"slide_type": ""}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show()
```

```python id="5JTCgOGj033x" editable=true slideshow={"slide_type": ""}
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

base_models = [
    ('LogisticRegression', LogisticRegression(max_iter=1000)),
    ('DecisionTree', DecisionTreeClassifier(random_state=42)),
    ('KNeighbors', KNeighborsClassifier(n_neighbors=3)),
    ('GaussianNB', GaussianNB())
]

voting = VotingClassifier(estimators=base_models, voting='soft')
voting.fit(class_train, y_class_train)

voting_models = dict(voting.named_estimators_)
voting_models['VotingClassifier'] = voting
voting_predictions = evaluate_classifiers(voting_models)
voting_scores = voting_predictions.apply(lambda predicted: accuracy_score(y_class_test, predicted))
display(voting_scores.to_frame('Accuracy'))
```

При мягком голосовании для каждого класса усредняются вероятности четырёх моделей. Ответом становится класс с максимальной средней вероятностью. Все модели имеют одинаковый вес.

**Вывод.** Голосование правильно распознало 73 из 80 снимков (91,25%) и обошло kNN, GaussianNB и дерево решений. Логистическая регрессия сама распознала 78 снимков (97,50%). Усреднение дало на пять правильных ответов меньше, чем лучшая одиночная модель.

<!-- #region id="NpoJ7k407pwz" editable=true slideshow={"slide_type": ""} -->
**Задание 3: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов** [**StackingClassifier**](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)

- В этом задании необходимо применить ансамблевый метод классификации StackingClassifier из библиотеки scikit-learn для решения задачи распознавания лиц из набора данных [Olivetti Faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).
-  StackingClassifier объединяет предсказания нескольких базовых классификаторов путем обучения метаклассификатора на их выходах, что позволяет улучшить качество классификации по сравнению с отдельными моделями и методом голосования VotingClassifier.
- Необходимо использовать несколько "слабых" классификаторов первого уровня, таких как LogisticRegression, DecisionTreeClassifier, KNeighborsClassifier и GaussianNB. Затем обучить метаклассификатор второго уровня (например, LogisticRegression или SVC) на выходах классификаторов первого уровня. Метаклассификатор будет учиться комбинировать предсказания базовых моделей оптимальным образом.
- Не забудьте предварительно обработать изображения перед подачей в модели:
  - Преобразовать изображения в вектора признаков (flatten)
  - Нормализовать значения пикселей (разделить на 255)
- После обучения, оцените качество классификации каждой модели на тестовой выборке, используя метрику accuracy, отчет классификации и построение матрицы ошибок.
- Сравните точность ансамбля с отдельными базовыми моделями и оцените эффект от их комбинирования.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 220} id="KKDImQ-H2vxr" outputId="7628eb70-f717-452f-d166-a816b5519330" editable=true slideshow={"slide_type": ""}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show()
```

```python id="RKlufzuJ2v26" editable=true slideshow={"slide_type": ""}
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold

stacking = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    stack_method='predict_proba'
)
stacking.fit(class_train, y_class_train)

stacking_models = dict(stacking.named_estimators_)
stacking_models['StackingClassifier'] = stacking
stacking_predictions = evaluate_classifiers(stacking_models)
stacking_scores = stacking_predictions.apply(lambda predicted: accuracy_score(y_class_test, predicted))
ensemble_scores = stacking_scores.copy()
ensemble_scores['VotingClassifier'] = voting_scores['VotingClassifier']
display(ensemble_scores.sort_values(ascending=False).to_frame('Accuracy'))
```

Мета-модель получает $4\cdot40=160$ вероятностей на снимок. Для каждой строки обучающего набора вероятности получены от моделей, которые обучались на остальных фолдах и этот снимок не видели. Для прогноза на тесте базовые модели обучены на всех 320 обучающих снимках.

**Вывод.** Стекинг распознал 73 из 80 снимков (91,25%), как и голосование. На этом разбиении логистическая регрессия осталась лучшей моделью. Подбор ансамбля требует отдельной валидации, а здесь мы сравнили фиксированные настройки на одном тестовом наборе.

<!-- #region id="-lcS45XkxkDI" editable=true slideshow={"slide_type": ""} -->
**Задание 4 (необязательное): Предсказание нижней половины лица по верхней с помощью алгоритмов градиентного бустинга**

- В этом задании необходимо применить алгоритмы градиентного бустинга - LightGBM, XGBoost и GradientBoostingRegressor - для решения интересной задачи регрессии на датасете лиц [Olivetti Faces](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).
- Цель - предсказать значения пикселей нижней половины лица по пикселям верхней половины.
- Каждое изображение лица представляет собой матрицу 64x64 в оттенках серого.
- Разделите изображения на верхнюю и нижнюю половины и обучите модельл предсказывать значения яркости пикселей нижней половины по значениям верхней.
- Сравните качество (по метрике $R^2$) и время обучения разных реализаций градиентного бустинга на этой задаче восстановления изображений.
- Посмотрите, насколько хорошо алгоритмы бустинга смогут достроить нижнюю часть лица по верхней.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 270} id="WW49Zf-RuE_J" outputId="7c785375-dc61-4b9d-9341-3efbe0f9b452" editable=true slideshow={"slide_type": ""}
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces

# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
n_samples = images.shape[0]

# Разделение изображений на верхнюю и нижнюю половины
upper_half = images[:, :32, :]  # Верхняя половина (первые 32 строки)
lower_half = images[:, 32:, :]  # Нижняя половина (последние 32 строки)

# Преобразование 2D изображений в 1D векторы
X = upper_half.reshape((n_samples, -1))
y = lower_half.reshape((n_samples, -1))

# Выбор одного примера для отображения
sample_index = 0  # Измените значение для выбора другого изображения

# Восстановление изображений из векторов
upper_face = X[sample_index].reshape(32, 64)
lower_face = y[sample_index].reshape(32, 64)

# Отображение верхней и нижней половин лица
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(upper_face, cmap='gray')
axes[0].set_title('Верхняя половина лица (X)')
axes[0].axis('off')

axes[1].imshow(lower_face, cmap='gray')
axes[1].set_title('Нижняя половина лица (y)')
axes[1].axis('off')

plt.show()
```

```python id="_Cj0wjm_hJM7" editable=true slideshow={"slide_type": ""}
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

upper_train, upper_test, lower_train, lower_test = train_test_split(
    pd.DataFrame(X), y, test_size=0.2, random_state=42, stratify=faces.target
)

# Сжимаем 2048 целевых пикселей, чтобы обучать по одному ансамблю деревьев на компоненту.
lower_pca = PCA(n_components=16, svd_solver='randomized', random_state=42)
lower_components = lower_pca.fit_transform(lower_train)
print(f'Доля объяснённой дисперсии: {lower_pca.explained_variance_ratio_.sum():.4f}')

boosting_regressors = {
    'LightGBM': LGBMRegressor(
        **boosting_params, max_bin=63, min_child_samples=5,
        colsample_bytree=0.25, n_jobs=1, verbosity=-1
    ),
    'XGBoost': XGBRegressor(
        **boosting_params, tree_method='hist', max_bin=63, colsample_bytree=0.25, n_jobs=1
    ),
    'GradientBoosting': GradientBoostingRegressor(**boosting_params, max_features=0.25)
}

reconstructions = {}
regression_results = []
for name, regressor in boosting_regressors.items():
    model = MultiOutputRegressor(regressor)
    start = perf_counter()
    model.fit(upper_train, lower_components)
    elapsed = perf_counter() - start
    predicted_components = model.predict(upper_test)
    predicted_pixels = lower_pca.inverse_transform(predicted_components).clip(0, 1)
    reconstructions[name] = predicted_pixels
    regression_results.append({
        'Модель': name,
        'R²': r2_score(lower_test, predicted_pixels, multioutput='uniform_average'),
        'Обучение, с': elapsed
    })

mean_lower = np.broadcast_to(lower_train.mean(axis=0), lower_test.shape)
print(f'R² прогноза средней нижней половиной: {r2_score(lower_test, mean_lower):.4f}')
display(pd.DataFrame(regression_results).set_index('Модель').round(4))

fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout='constrained')
for i, row in enumerate(axes):
    upper_pixels = upper_test.iloc[i].to_numpy()
    examples = {'Оригинал': lower_test[i]}
    for name, predicted in reconstructions.items():
        examples[name] = predicted[i]
    for (name, lower_pixels), ax in zip(examples.items(), row):
        face = np.concatenate([upper_pixels, lower_pixels]).reshape(64, 64)
        ax.imshow(face, cmap='gray', vmin=0, vmax=1)
        ax.axhline(31.5, color='tab:orange', linewidth=1)
        ax.set_title(name)
        ax.axis('off')
plt.show()
```

Для каждой нижней половины используем 16 координат PCA вместо 2048 яркостей. PCA обучается только по нижним половинам обучающих изображений. Каждый ансамбль возвращает 16 координат, после обратного преобразования ограничиваем яркости диапазоном $[0,1]$. Сравниваем среднее $R^2$ по 2048 пикселям. В таблице измеряется время обучения регрессоров, общий для них шаг PCA выполняется отдельно.

**Вывод.** Все три модели превзошли среднюю нижнюю половину ($R^2=-0{,}0080$). LightGBM показал максимальный $R^2=0{,}5430$ и минимальное время обучения, около 11 с. У XGBoost и GradientBoosting получились близкие значения $R^2$ (0,5322 и 0,5342). На примерах видны общие контуры лица, а рот и мелкие детали выглядят сглаженными. Первые 16 компонент объясняют 77,85% дисперсии нижних половин в обучающей выборке.

## Ответы на [вопросы для самопроверки](questions.md)

1. `GradientBoostingClassifier` строит деревья на отрицательных градиентах функции потерь и ищет пороги по значениям признаков. XGBoost приближает изменение потерь разложением второго порядка, используя градиенты, гессианы и регуляризацию листьев. В этом опыте `tree_method='hist'` группирует значения в интервалы, а стандартный `grow_policy='depthwise'` сначала обрабатывает вершины ближе к корню. LightGBM тоже строит гистограммы градиентов и гессианов, но выбирает лист с наибольшим выигрышем среди доступных листьев. См. [документацию XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html) и [LightGBM](https://lightgbm.readthedocs.io/en/stable/Features.html).
2. Если цена ошибки высока, сначала сравнивают качество и затем учитывают время обучения. При частом переобучении время становится важнее. При переходе к 400 классам в этой схеме на один раунд бустинга приходится примерно в 10 раз больше деревьев, а при 500 признаках уменьшается стоимость поиска разбиения. Итог зависит также от числа снимков и параметров деревьев. При неизменном общем числе снимков объектов на класс станет слишком мало для аналогичного разбиения и оценки.
3. Все три реализации обучают ансамбли неглубоких деревьев с одинаковым числом раундов на одних и тех же пикселях. Класс 16 дал больше всего ошибок в сумме (6). Снимков каждого человека мало, а изменения освещения и выражения лица меняют сразу много яркостей. Эти факторы могут затруднять распознавание, но по двум тестовым снимкам нельзя установить причину ошибок класса 16.
4. Слабый классификатор даёт ограниченное качество сам по себе. В бустинге он должен давать полезный шаг улучшения ансамбля. В голосовании логистическая регрессия, дерево и kNN используют разные правила. При несовпадающих ошибках правильные прогнозы одних моделей могут компенсировать ошибки других. При мягком голосовании слишком уверенная ошибочная вероятность может ухудшить общий результат.
5. При равенстве числа голосов `argmax` выбирает первый максимум в порядке кодов классов. Для Olivetti это меньший номер класса среди претендентов. При равенстве средних вероятностей действует то же правило. Систематическое преимущество младших меток при ничьих может изменить precision, recall и столбцы матрицы ошибок.
6. По верхней половине трудно однозначно восстановить форму рта, выражение лица и тени на подбородке. Измеренный $R^2$ также зависит от сжатия цели и точности регрессии. В нейросети skip-связь передаёт локальные признаки верхней части декодеру в обход узкого слоя, что может улучшить согласованность на границе. Видимые пиксели в нашем примере уже просто копируются при визуализации. Скрытые детали по-прежнему нужно предсказывать, поэтому рост $R^2$ не гарантирован.
7. При сильном шуме бэггинг часто устойчивее, потому что модели независимо обучаются на бутстрэп-выборках, а их прогнозы усредняются. Бустинг добавляет модели, направленные на уменьшение текущих потерь, из-за чего шумовые точки с большими ошибками могут влиять на серию последующих шагов. Устойчивость зависит от функции потерь, глубины и регуляризации.
8. Три детерминированные копии дадут одинаковые метки и вероятности. После голосования качество останется тем же, а при последовательном выполнении обучение и прогноз потребуют примерно втрое больше работы. Если копии добавляются к другим моделям, их общий вес увеличится.
9. Начинают с нескольких моделей с разными ошибками и проверяют добавления на валидации. Мета-модель обучают по предсказаниям вне обучающего фолда, а её регуляризацию и состав ансамбля выбирают по внешней валидации или вложенной кросс-валидации. На Olivetti каждая дополнительная модель даёт ещё 40 столбцов, так что увеличение ансамбля повышает риск переобучения на 320 строках.
10. Если, например, умножить один неинформативный признак на $10^6$, он будет доминировать в евклидовом расстоянии kNN. Деревья почти сохранят прежние разбиения, так как порядок значений не изменился. У kNN могут появиться уверенные неверные прогнозы, и мягкое голосование с большим весом kNN будет ошибаться чаще. Преобразование можно включить в `Pipeline` для kNN, чтобы его параметры вычислялись по обучающей части каждого фолда.
