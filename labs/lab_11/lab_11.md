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

<!-- #region id="0j_kTt7qVxeX" editable=true slideshow={"slide_type": ""} -->
## Random forest (Случайный лес)

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 18.12.2026

Жесткий дедлайн (50 баллов): 25.12.2026

<!-- #endregion -->

<!-- #region id="hwRT_4l_KybQ" editable=true slideshow={"slide_type": ""} -->
# Задание 1. Обучите классификатор Random Forest для решения задачи бинарной классификации: для каждого человека научиться предсказывать, выживет ли он при крушении Титаника.

Ссылка на датасет: https://www.kaggle.com/c/titanic/data
<!-- #endregion -->

<!-- #region id="6-SQIKsyWzDK" editable=true slideshow={"slide_type": ""} -->
## Устанавливаем зависимости
<!-- #endregion -->

Для работы нужны pandas, NumPy, SciPy, Matplotlib и scikit-learn из окружения курса.

```python id="rT_eTIY5W9_h" editable=true slideshow={"slide_type": ""}
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

seed = 42
```

<!-- #region id="AedM9KndWzMB" editable=true slideshow={"slide_type": ""} -->
## Импортируем датасет
<!-- #endregion -->

Используем размеченный `train.csv` из соревнования Kaggle. Можно положить его рядом с ноутбуком. Если локального файла нет, читаем [копию этого CSV](https://github.com/dsindy/kaggle-titanic/blob/f481cc721046e89982cd8155083b517034225b6a/data/train.csv). В конкурсном `test.csv` нет столбца `Survived`, поэтому для расчёта метрик выделим свою тестовую часть из `train.csv`.

```python id="CJ3mE4JpXGZE" editable=true slideshow={"slide_type": ""}
data_path = Path('train.csv')
mirror_url = ('https://raw.githubusercontent.com/dsindy/kaggle-titanic/'
              'f481cc721046e89982cd8155083b517034225b6a/data/train.csv')
titanic = pd.read_csv(data_path if data_path.is_file() else mirror_url)

assert titanic.shape == (891, 12)
assert titanic['PassengerId'].is_unique
assert set(titanic['Survived']) == {0, 1}
```

<!-- #region id="h8LokBddKybd" editable=true slideshow={"slide_type": ""} -->
## Производим разведовательный анализ данных

Получим представление о данных в датасете:
<!-- #endregion -->

```python id="yq0aqSApXhTf" editable=true slideshow={"slide_type": ""}
display(titanic.head())
display(titanic.isna().sum().loc[lambda counts: counts > 0].rename('Пропуски').to_frame())
display(titanic['Survived'].value_counts().sort_index().rename('Пассажиры').to_frame())

survival = titanic.pivot_table(index='Pclass', columns='Sex', values='Survived')
display(survival.round(3))
ax = survival.plot.bar(figsize=(6, 3), rot=0)
ax.set(title='Выживаемость по полу и классу билета', xlabel='Класс билета',
       ylabel='Доля выживших', ylim=(0, 1))
ax.legend(title='Пол')
plt.show()
```

В данных 549 погибших и 342 выживших. У женщин доля выживших выше во всех трёх классах билета. Возраст отсутствует у 177 пассажиров, каюта — у 687, порт посадки — у двоих.

<!-- #region id="-4VJEzN8Kybi" editable=true slideshow={"slide_type": ""} -->
## Сформируем обучающую и тестовую выборки:

<!-- #endregion -->

```python id="v40NR9NWXhy-" editable=true slideshow={"slide_type": ""}
raw_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Cabin', 'Embarked']
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    titanic[raw_features], titanic['Survived'],
    test_size=0.2, stratify=titanic['Survived'], random_state=seed
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
print(f'Обучение: {len(y_train)}, тест: {len(y_test)}')
```

<!-- #region id="mY9E-4bBKybn" editable=true slideshow={"slide_type": ""} -->
## Feature Engineering

Поработаем с признаками, выделим важные, изменим форму их представления (при надобности)
<!-- #endregion -->

Оставим класс билета, пол, возраст, состав семьи, стоимость и порт посадки. Размер семьи включает самого пассажира: $\mathrm{FamilySize}=\mathrm{SibSp}+\mathrm{Parch}+1$. Из каюты берём признак наличия записи, у возраста также сохраняем индикатор пропуска. Числа заполняем медианой, категории — частым значением, затем кодируем категории через one-hot. `Pipeline` вычисляет медианы и категории заново на обучающей части каждого фолда.

```python id="HTK4tZTAYsQJ" editable=true slideshow={"slide_type": ""}
def make_features(data):
    features = data.drop(columns='Cabin').copy()
    features['FamilySize'] = data['SibSp'] + data['Parch'] + 1
    features['AgeMissing'] = data['Age'].isna().astype(int)
    features['CabinKnown'] = data['Cabin'].notna().astype(int)
    return features


X_train = make_features(X_train_raw)
X_test = make_features(X_test_raw)
numeric = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'AgeMissing', 'CabinKnown']
categorical = ['Pclass', 'Sex', 'Embarked']
preprocessing = ColumnTransformer([
    ('numeric', SimpleImputer(strategy='median'), numeric),
    ('categorical', make_pipeline(
        SimpleImputer(strategy='most_frequent'),
        OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    ), categorical),
])
display(X_train.head())
```

<!-- #region id="9Hpb-KlSZVMy" editable=true slideshow={"slide_type": ""} -->
## Построение базовой модели:
<!-- #endregion -->

Бэггинг из [лекции 13](../../lectures/lecture_13/lecture_13.md) строит деревья на выборках с возвращением. В случайном лесе из [лекции 14](../../lectures/lecture_14/lecture_14.md) в каждом узле дополнительно выбираем случайное подмножество признаков. Критерий Джини из [лекции 12](../../lectures/lecture_12/lecture_12.md) равен $H(R)=\sum_k p_k(1-p_k)=1-\sum_k p_k^2$. Выбираем признак $j$ и порог $t$, максимизирующие функционал качества разбиения

$$Q(R,j,t)=H(R)-\frac{|R_l|}{|R|}H(R_l)-\frac{|R_r|}{|R|}H(R_r),$$

где $R$ — исходный узел, а $R_l$ и $R_r$ — дочерние узлы. В scikit-learn лес выбирает класс с наибольшей средней вероятностью по деревьям.

```python id="_6GkXyKGZiMy" editable=true slideshow={"slide_type": ""}
base_forest = make_pipeline(
    preprocessing, RandomForestClassifier(n_estimators=100, random_state=seed, oob_score=True)
)
base_forest.fit(X_train, y_train)
y_pred_base = base_forest.predict(X_test)
```

<!-- #region id="n-W1QwERZ8Gn" editable=true slideshow={"slide_type": ""} -->
## Оценка точности модели:
<!-- #endregion -->

<!-- #region id="uDy7Y4E4am69" editable=true slideshow={"slide_type": ""} -->
### Напишите функцию, принимающую на вход аргументы y_pred, y_test и выполняющую визуализацию матрицы ошибок и отчета классификации
<!-- #endregion -->

Положительный класс — `Survived=1`. При порядке меток `[0, 1]` строки матрицы соответствуют истинному классу, столбцы — предсказанному. Формулы из [лекции 9](../../lectures/lecture_09/lecture_09.md) и [лекции 14](../../lectures/lecture_14/lecture_14.md):

$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}.
$$

```python id="O9h6cWIrZ9Le" editable=true slideshow={"slide_type": ""}
def show_classification(y_pred, y_test):
    labels = [0, 1]
    names = ['Не выжил', 'Выжил']
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=labels, display_labels=names, cmap='Blues', colorbar=False
    )
    plt.xlabel('Предсказанный класс')
    plt.ylabel('Фактический класс')
    plt.tight_layout()
    plt.show()
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=names, zero_division=0, output_dict=True
    )
    report_table = pd.DataFrame(report).T.drop(index='accuracy')
    report_table['support'] = report_table['support'].astype(int)
    display(report_table.round(3))
```

<!-- #region id="i41JeZ4jatU3" editable=true slideshow={"slide_type": ""} -->
### Оцените точность модели:
<!-- #endregion -->

```python id="J6mnzmr-a55M" editable=true slideshow={"slide_type": ""}
show_classification(y_pred_base, y_test)
base_cv_scores = cross_val_score(base_forest, X_train, y_train, cv=cv, scoring='accuracy')
print(f"Accuracy CV: {base_cv_scores.mean():.4f}")
print(f"OOB accuracy: {base_forest.named_steps['randomforestclassifier'].oob_score_:.4f}")
print(f"Accuracy test: {accuracy_score(y_test, y_pred_base):.4f}")
```

<!-- #region id="mGpNzrqKa-o-" editable=true slideshow={"slide_type": ""} -->
## Настройка гиперпараметров модели:
<!-- #endregion -->

<!-- #region id="ev_8vFTUbIQC" editable=true slideshow={"slide_type": ""} -->
RandomSearchCV
<!-- #endregion -->

В обоих поисках используем 16 комбинаций, одинаковые пять стратифицированных фолдов и среднюю accuracy. Случайный поиск выбирает долю признаков из интервала $[0.2,1)$, а сетка проверяет заранее заданные значения. Тестовую выборку используем только для оценки готовых моделей.

```python id="-KrLGqfEbFj6" editable=true slideshow={"slide_type": ""}
search_forest = Pipeline([
    ('preprocessing', preprocessing),
    ('forest', RandomForestClassifier(random_state=seed)),
])
random_search = RandomizedSearchCV(
    search_forest,
    {
        'forest__n_estimators': [60, 100, 160, 220],
        'forest__max_depth': [4, 6, 10, None],
        'forest__min_samples_leaf': [1, 2, 4],
        'forest__max_features': uniform(0.2, 0.8),
    },
    n_iter=16, cv=cv, scoring='accuracy', random_state=seed
)
random_search.fit(X_train, y_train)
print(random_search.best_params_)
print(f"Accuracy CV: {random_search.best_score_:.4f}")
```

<!-- #region id="yfHfNr8mbJGg" -->
GridSearchCV
<!-- #endregion -->

```python id="LelJW7VdbKCu" editable=true slideshow={"slide_type": ""}
grid_search = GridSearchCV(
    search_forest,
    {
        'forest__n_estimators': [60, 160],
        'forest__max_depth': [6, None],
        'forest__min_samples_leaf': [1, 4],
        'forest__max_features': [0.4, 0.8],
    },
    cv=cv, scoring='accuracy'
)
grid_search.fit(X_train, y_train)
print(grid_search.best_params_)
print(f"Accuracy CV: {grid_search.best_score_:.4f}")
```

<!-- #region id="e8ilf308rPB8" editable=true slideshow={"slide_type": ""} -->
## Оценка лучшей модели:
<!-- #endregion -->

```python id="Bg61rmBGrU94" editable=true slideshow={"slide_type": ""}
searches = {'RandomizedSearchCV': random_search, 'GridSearchCV': grid_search}
best_name = max(searches, key=lambda name: searches[name].best_score_)
best_forest = searches[best_name].best_estimator_
y_pred_best = best_forest.predict(X_test)

search_results = pd.DataFrame({
    'Число комбинаций': [len(search.cv_results_['params']) for search in searches.values()],
    'Accuracy CV': [search.best_score_ for search in searches.values()],
}, index=searches.keys())
display(search_results.round(4))
print(f'Выбран по CV: {best_name}')
show_classification(y_pred_best, y_test)
print(f'Accuracy test: {accuracy_score(y_test, y_pred_best):.4f}')
```

Случайный поиск дал 82,45% на CV, сетка — 82,31%, базовый лес — 81,32%. На отложенной выборке базовый лес угадал 140 из 179 ответов (78,21%), настроенный — 137 (76,54%). После настройки ложных прогнозов выживания стало 16 вместо 18, а пропущенных выживших — 26 вместо 21. Полнота класса «Выжил» снизилась с 69,6% до 62,3%.

### Число деревьев, `FamilySize` и важность признаков

Для сравнения числа деревьев меняем только `n_estimators`. В опыте с размером семьи исключаем только `FamilySize`, сохраняя `SibSp`, `Parch` и те же фолды. В обоих опытах используем обучающую выборку.

```python
tree_counts = [25, 60, 100, 200]
tree_scores = []
for count in tree_counts:
    model = clone(search_forest).set_params(forest__n_estimators=count)
    tree_scores.append(cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy').mean())

curve = pd.Series(tree_scores, index=tree_counts, name='Accuracy CV')
display(curve.round(4).to_frame())
ax = curve.plot(marker='o', figsize=(6, 3), xticks=tree_counts)
ax.set(xlabel='Число деревьев', ylabel='Средняя accuracy CV')
ax.grid(alpha=0.3)
plt.show()

without_family = clone(base_forest).set_params(
    columntransformer__transformers=[
        ('numeric', SimpleImputer(strategy='median'), [col for col in numeric if col != 'FamilySize']),
        preprocessing.transformers[1],
    ]
)
without_family_scores = cross_val_score(
    without_family, X_train.drop(columns='FamilySize'), y_train, cv=cv, scoring='accuracy'
)
family_comparison = pd.DataFrame({
    'Без FamilySize': without_family_scores,
    'С FamilySize': base_cv_scores,
}, index=pd.Index(range(1, 6), name='Фолд'))
family_comparison['Разница'] = family_comparison['С FamilySize'] - family_comparison['Без FamilySize']
display(family_comparison.round(4))
display(family_comparison.mean().round(4).rename('Среднее'))
```

График слева показывает среднее уменьшение нечистоты (MDI) по входам деревьев после кодирования. Справа измеряем, на сколько падает тестовая accuracy при перемешивании одного столбца перед предобработкой. Для категорий справа переставляются исходные значения целиком, поэтому оценки двух графиков имеют разный масштаб.

```python
encoded_names = best_forest.named_steps['preprocessing'].get_feature_names_out()
importance = pd.Series(best_forest.named_steps['forest'].feature_importances_, index=encoded_names)
permutation = permutation_importance(
    best_forest, X_test, y_test, n_repeats=20, scoring='accuracy', random_state=seed
)
permutation_scores = pd.Series(permutation.importances_mean, index=X_test.columns).sort_values()
permutation_std = pd.Series(permutation.importances_std, index=X_test.columns)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
importance.nlargest(10).sort_values().plot.barh(ax=axes[0], title='Важность по Джини')
permutation_scores.plot.barh(
    ax=axes[1], xerr=permutation_std[permutation_scores.index].to_numpy(),
    title='Важность по перестановке на тесте'
)
axes[0].set_xlabel('Доля суммарного уменьшения нечистоты')
axes[1].set_xlabel('Падение accuracy (полосы: ±1 стандартное отклонение)')
plt.show()
```

Среди проверенных размеров леса лучший результат CV у 100 деревьев (81,32%), а у 200 — 81,04%. Добавление `FamilySize` подняло среднюю accuracy с 80,48% до 81,32% при фиксированных настройках. На двух фолдах качество совпало, на трёх выросло. Эти результаты относятся к одному разбиению на фолды. При перемешивании пола тестовая accuracy упала в среднем на 16,20 процентного пункта, при перемешивании класса билета — на 7,49. Важность по Джини также выделяет признаки пола, а среди числовых признаков — стоимость билета и возраст.

<!-- #region id="6yaKkCFGrbcK" editable=true slideshow={"slide_type": ""} -->
# Задание 2. Решите задачу из предыдущего пункта используя другие, ранее изученные классификаторы. Сравните их точность предсказания с Random Forest
<!-- #endregion -->

Дерево решений разбиралось в [лекции 12](../../lectures/lecture_12/lecture_12.md), логистическая регрессия — в [лекции 7](../../lectures/lecture_07/lecture_07.md), kNN — в [лекции 10](../../lectures/lecture_10/lecture_10.md). Для логистической регрессии и kNN стандартизируем признаки внутри конвейера. Для ориентира добавим предсказание самого частого класса.

```python id="L6NtNp3Pr7IT" editable=true slideshow={"slide_type": ""}
models = {
    'Большинство': DummyClassifier(strategy='most_frequent'),
    'Дерево решений': DecisionTreeClassifier(random_state=seed),
    'Логистическая регрессия': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'kNN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
results = [
    ('Random Forest (базовый)', base_cv_scores.mean(), accuracy_score(y_test, y_pred_base)),
    ('Random Forest (настроенный)', searches[best_name].best_score_,
     accuracy_score(y_test, y_pred_best)),
]
for name, classifier in models.items():
    model = make_pipeline(clone(preprocessing), classifier)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    results.append((name, scores.mean(), model.score(X_test, y_test)))

comparison = pd.DataFrame(results, columns=['Модель', 'Accuracy CV', 'Accuracy test'])
comparison = comparison.set_index('Модель')
display(comparison.round(4))
ax = comparison['Accuracy test'].sort_values().plot.barh(figsize=(7, 4), xlim=(0, 1))
ax.set(xlabel='Accuracy на тесте', ylabel='')
plt.tight_layout()
plt.show()
```

На этом тесте логистическая регрессия и kNN дали по 80,45%, базовый лес — 78,21%, настроенный — 76,54%, отдельное дерево — 73,18%. Все модели превзошли прогноз по самому частому классу (61,45%). Порядок моделей по accuracy на CV и на тесте различается.

<!-- #region id="Ok4UVapNuBEr" editable=true slideshow={"slide_type": ""} -->
# Задание 2.1 (Не обязательно). Реализуйте функцию, для взаимодействия с обученной Вами моделью

* Функция должна принимать на вход обученную модель классификатора;

* После вызова функции, у пользователя через консоль запрашиваются значения признаков. При запросе значений нужно вывести пояснения о типе и диапазоне возможных значений. Также реализуйте обработку исключений;

* После ввода значений для всех признаков в консоль, выводится результат работы классификатора.
<!-- #endregion -->

```python id="R45z2E1KwT0M" editable=true slideshow={"slide_type": ""}
def predict_passenger(model):
    try:
        pclass = int(input('Класс билета (целое 1, 2 или 3): '))
        sex = input('Пол (male/female): ').strip().lower()
        age_text = input('Возраст (число от 0 до 100 или пусто, если неизвестен): ').strip()
        age = float(age_text) if age_text else np.nan
        sibsp = int(input('Братья, сёстры и супруги на борту (целое от 0): '))
        parch = int(input('Родители и дети на борту (целое от 0): '))
        fare = float(input('Стоимость билета (неотрицательное число): '))
        cabin = input('Каюта (строка, например C85, или пусто): ').strip()
        embarked = input('Порт посадки (C/Q/S или пусто): ').strip().upper()

        if pclass not in (1, 2, 3) or sex not in ('male', 'female'):
            raise ValueError('проверьте класс билета и пол')
        if age_text and not 0 <= age <= 100:
            raise ValueError('возраст должен быть от 0 до 100')
        if sibsp < 0 or parch < 0 or not np.isfinite(fare) or fare < 0:
            raise ValueError('число родственников и стоимость должны быть неотрицательными')
        if embarked not in ('C', 'Q', 'S', ''):
            raise ValueError('для порта введите C, Q, S или оставьте поле пустым')
    except (ValueError, EOFError) as error:
        print(f'Ошибка ввода: {error}')
        return

    passenger = pd.DataFrame(
        [[pclass, sex, age, sibsp, parch, fare, cabin or None, embarked or np.nan]],
        columns=raw_features
    )
    survived = model.predict(make_features(passenger))[0]
    print('Прогноз: выжил(а)' if survived else 'Прогноз: не выжил(а)')
    return survived


# Для ручного запуска раскомментируйте строку.
# predict_passenger(best_forest)

```

## Ответы на вопросы для самопроверки

1. Сам факт отсутствия записи может быть связан с классом билета или условиями сбора данных. Поэтому сохраняем `AgeMissing` и `CabinKnown`. Числовой возраст заполняем медианой обучающей части. Для каюты можно было бы выделить палубу и категорию «неизвестно», но здесь используем только наличие записи. Чтобы проверить пользу индикаторов, можно сравнить качество по CV с ними и без них.
2. При кодировании числами от 0 до $n-1$ на упорядоченной оси есть $n-1$ порогов между соседними кодами, и смена порядка меняет доступные группировки. Для one-hot у каждого из $n$ бинарных столбцов один порог между 0 и 1, если в узле присутствуют оба значения. Порог отделяет одну категорию от остальных. Всех неупорядоченных бинарных разбиений множества из $n$ категорий было бы $2^{n-1}-1$.
3. Глубокое дерево может подстроиться под шум своей бутстреп-выборки. Усреднение прогнозов уменьшает разброс, особенно если ошибки деревьев слабо коррелируют. При одинаковой дисперсии $\sigma^2$ и средней корреляции $\rho$ дисперсия среднего по $B$ деревьям равна $\sigma^2[\rho+(1-\rho)/B]$. Случайный выбор признаков помогает уменьшить $\rho$. Ансамбль всё ещё может переобучиться, например при утечке или подборе по тесту.
4. На $N$ извлечениях с возвращением объект не попадёт в выборку дерева с вероятностью $(1-1/N)^N\approx e^{-1}$. Для объекта агрегируем прогнозы только таких деревьев, затем считаем метрику по объектам с OOB-прогнозом. Это внутренняя оценка качества на новых данных, но строгая несмещённость не гарантируется. Для каждого объекта голосует часть леса, а предобработка в нашем конвейере обучена на всей обучающей части. Поэтому для настройки используем CV, где предобработка переобучается на каждом фолде.
5. Универсального порога нет. Его оценивают по выходу кривой CV или OOB на плато при неизменных остальных параметрах. При малом числе деревьев прогноз сильнее зависит от состава случайных выборок, а оценка OOB становится менее стабильной. После стабилизации дополнительные деревья увеличивают время и память при небольшом изменении метрики.
6. Гарантированного победителя нет. Если сильно влияет только `max_features`, сетка по нескольким параметрам тратит часть бюджета, повторяя одни и те же доли признаков. Случайный поиск пробует больше разных долей. В scikit-learn доля превращается в целое число признаков ($\max(1,\lfloor f m\rfloor)$), так что соседние значения могут дать одинаковое разбиение пространства поиска.
7. `max_depth=None` допустимо, а целое `min_samples_split=1` вызывает ошибку валидации scikit-learn. При допустимом минимуме 2 дерево без ограничения глубины может выделять мелкие группы и запоминать шум. Это усложняет правила, а изменение тестового качества проверяется экспериментом.
8. При метках `[0,1]` столбец прогнозов класса 0 будет нулевым ($TN=FN=0$). Можно проверить признаки и вероятности, затем на валидации поднять порог для класса 1 и выбрать его по кривой precision–recall с ограничением на precision. В этом случае исходный precision равен доле выживших. Улучшение precision при изменении порога зависит от того, насколько хорошо модель ранжирует пассажиров.
9. Важность помогает понять, от каких признаков зависит модель. `feature_importances_` суммирует взвешенное уменьшение нечистоты на обучении и может выделять признаки со множеством порогов. `permutation_importance` на отложенных данных проверяет падение качества. Она полезнее для проверки вклада в обобщение, но коррелированные признаки могут подменять друг друга, и отдельная перестановка способна создавать нереалистичные комбинации. Можно переставлять связанные признаки совместно или сравнить CV после исключения всей группы. Важность не доказывает причинность.
10. Один порог по `FamilySize` описывает условие на сумму `SibSp` и `Parch`, для которого дереву иначе может понадобиться несколько разбиений. Проверяем парные разницы на тех же фолдах при одинаковой модели, как в опыте выше. Для сравнения с тюнингом можно повторить опыт на нескольких разбиениях или применить вложенную CV, подбирая параметры во внутренних фолдах. Финальный тест оставляем для оценки выбранной конфигурации.
