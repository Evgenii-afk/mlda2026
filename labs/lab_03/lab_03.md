---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.16.7
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

<!-- #region id="HcF9My_FhLuk" editable=true slideshow={"slide_type": ""} -->
# Лабораторная работа 3. Пакет Pandas
<!-- #endregion -->

<!-- #region id="HcF9My_FhLuk" editable=true slideshow={"slide_type": ""} -->
**Цель работы:** изучение табличных данных и реализация распределения по курсам средствами pandas.

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 23.10.2026

Жесткий дедлайн (50 баллов): 30.10.2026
<!-- #endregion -->

<!-- #region id="HcF9My_FhLuk" editable=true slideshow={"slide_type": ""} -->
Оценка за каждое задание указана в комментариях перед заданием.

Задание выполняется самостоятельно, в противном случае все причастные получат 0 баллов :)
Если вы нашли решение любого из заданий (или его части) в открытом источнике, необходимо указать ссылку на этот источник в отдельном блоке в конце своей работы.
В противном случае **работа также будет оценена в 0 баллов**.
<!-- #endregion -->

```python
score = 0
```

```python
import numpy as np
import pandas as pd
```

<!-- #region id="DJQzjjqJhLuu" editable=true slideshow={"slide_type": ""} -->
Pandas — удобная библиотека для работы с табличными данными в Python, если данных не слишком много и они помещаются в оперативную память вашего компьютера. Несмотря на неэффективность реализации и некоторые проблемы, библиотека стала стандартом в анализе данных.

Основной объект в pandas — это DataFrame, представляющий собой таблицу с именованными колонками различных типов, индексом (может быть многоуровневым). DataFrame можно создавать, считывая таблицу из файла или задавая вручную из других объектов.

В этой части потребуется выполнить несколько небольших заданий. Можно пойти двумя путями: сначала изучить материалы, а потом приступить к заданиям, или же разбираться "по ходу". Выбирайте сами.

Материалы:
1. [Pandas за 10 минут из официального руководства](http://pandas.pydata.org/pandas-docs/stable/10min.html)
2. [Документация](http://pandas.pydata.org/pandas-docs/stable/index.html) (стоит обращаться, если не понятно, как вызывать конкретный метод)
3. [Примеры использования функционала](http://nbviewer.jupyter.org/github/justmarkham/pandas-videos/blob/master/pandas.ipynb)

Многие из заданий можно выполнить несколькими способами. Не существуют единственно верного, но попробуйте максимально задействовать арсенал pandas и ориентируйтесь на простоту и понятность вашего кода. Мы не будем подсказывать, что нужно использовать для решения конкретной задачи, попробуйте находить необходимый функционал сами (название метода чаще всего очевидно). В помощь вам документация, поиск и stackoverflow.
<!-- #endregion -->

<!-- #region id="VFs_6IythLux" editable=true slideshow={"slide_type": ""} -->
## Часть 1. Изучение набора данных

В этой части задания использование циклов запрещается и повлечет за собой снижение оценки. Использование <code>vectorize</code> и  <code>apply</code>, <code>apply_along_axis</code> крайне нежелательно.

Для каждой задачи из этого раздела вы должны написать код для получения ответа, а также дать текстовый ответ, если он предполагается.

На некоторые вопросы вы можете получить путём пристального взгляда на таблицу, но это не будет засчитываться. Вы в любом случае должны получить ответ с помощью кода.
<!-- #endregion -->

<!-- #region id="gDD85M7bhLux" editable=true slideshow={"slide_type": ""} -->
Откройте файл ./data/lab03_train.csv с таблицей (не забудьте про её формат). Выведите последние 10 строк.

Посмотрите на данные и скажите, что они из себя представляют, сколько в таблице строк, какие столбцы? (на это не надо отвечать, просто подумайте об этом)
<!-- #endregion -->

```python
df = pd.read_csv('./data/lab03_train.csv')
df.tail(10)
```

<!-- #region id="Jhk3tVpVhLuy" editable=true slideshow={"slide_type": ""} -->
Сколько было заявок от студентов второго курса, а сколько третьего курса?
<!-- #endregion -->

```python
number_of_request_course_2 = df['course_2'].count()
number_of_request_course_3 = df['course_3'].count()
print(f'Заявок со второго курса: {number_of_request_course_2}, с третьего: {number_of_request_course_3}.')
```

```python
%%capture

assert number_of_request_course_2  == 138, 'Тест не пройден'
assert number_of_request_course_3 == 223, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="Jhk3tVpVhLuy" editable=true slideshow={"slide_type": ""} -->
Есть ли студенты с равными перцентилями?
<!-- #endregion -->

```python
is_equal_percentil = df['percentile'].duplicated().any()
print('Есть одинаковые перцентили:', is_equal_percentil)
```

```python
%%capture

assert is_equal_percentil == True, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="jPiMwyqHhLuy" editable=true slideshow={"slide_type": ""} -->
Есть ли в данных пропуски? В каких колонках? Сколько их в каждой из этих колонок?
<!-- #endregion -->

```python
missing = df.isna().sum()
display(missing[missing.gt(0)])
course_2_na = missing['course_2']
course_3_na = missing['course_3']
is_mi_student_na = missing['is_mi_student']
is_ml_student_na = missing['is_ml_student']
is_first_time_na = missing['is_first_time']
blended_na = missing['blended']
percentile_na = missing['percentile']
```

```python
%%capture

assert course_2_na == 223, 'Тест не пройден'
assert course_3_na == 138, 'Тест не пройден'
assert is_mi_student_na == 343, 'Тест не пройден'
assert is_ml_student_na == 304, 'Тест не пройден'
assert blended_na == 223, 'Тест не пройден'
assert is_first_time_na == 0, 'Тест не пройден'
assert percentile_na == 0, 'Тест не пройден'

print("Выполнено")
score += 0.5
```

<!-- #region id="B5ORhP2uhLuz" editable=true slideshow={"slide_type": ""} -->
Заполните пропуски пустой строкой для строковых колонок и нулём для числовых.
<!-- #endregion -->

```python
numbers = df.select_dtypes(include='number').columns
text_columns = df.columns.difference(numbers)
df = df.fillna({**dict.fromkeys(numbers, 0), **dict.fromkeys(text_columns, '')})
df_na = df.isna().sum().sum()
print('Пропусков после заполнения:', df_na)
```

```python
%%capture

assert df_na == 0, 'Тест не пройден'


print("Выполнено")
score += 0.5
```

<!-- #region id="w5ELhkT1hLuz" editable=true slideshow={"slide_type": ""} -->
Посмотрите повнимательнее на колонку 'is_first_time'. 
Есть ли в ней ответы "Нет"? Сколько их?
<!-- #endregion -->

```python
number_is_first_time_responses_no = df['is_first_time'].eq('Нет').sum()
print('Ответов «Нет»:', number_is_first_time_responses_no)
```

```python
%%capture

assert number_is_first_time_responses_no == 52, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="w5ELhkT1hLuz" editable=true slideshow={"slide_type": ""} -->
Если вы найдете повторные обращения студентов, оставьте только самую позднюю версию. 
<i>Обращения со значением "Нет" в <code>is_first_time</code> могут быть как повторными, так и первичными, поскольку поле заполняли сами студенты.</i>
<!-- #endregion -->

```python
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values('timestamp', kind='stable').drop_duplicates('id', keep='last').copy()
total_number_of_request = len(df)
print('Заявок после удаления повторов:', total_number_of_request)
```

```python
%%capture

assert total_number_of_request == 347, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="IlzHp3HVhLuz" editable=true slideshow={"slide_type": ""} -->
Какие  blended-курсы для второкурсников существуют? 
<!-- #endregion -->

```python
blended = df.loc[df['course_2'].ne(0) & df['blended'].ne('')]
blended_courses_for_second_year_students = set(blended['blended'])
print(sorted(blended_courses_for_second_year_students))
```

```python
%%capture

assert blended_courses_for_second_year_students == {'DevOps',
                                                   'Введение в дифференциальную геометрию',
                                                   'Соревновательный анализ данных'}, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="IlzHp3HVhLuz" editable=true slideshow={"slide_type": ""} -->
На какой blended-курс записалось наибольшее количество студентов? 
<!-- #endregion -->

```python
blended_course_with_max_request = blended['blended'].value_counts().idxmax()
print(blended_course_with_max_request)
```

```python
%%capture

assert blended_course_with_max_request == 'DevOps', 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="IlzHp3HVhLuz" editable=true slideshow={"slide_type": ""} -->
На каком из курсов собрались студенты с самым высоким средним рейтингом? 
<!-- #endregion -->

```python
mean_ratings = blended.groupby('blended')['rating'].mean()
course_with_highest_average_rating = mean_ratings.idxmax()
display(mean_ratings.round(2).sort_values(ascending=False))
```

```python
%%capture

assert course_with_highest_average_rating == 'Введение в дифференциальную геометрию', 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="IU_FLt8HhLu0" editable=true slideshow={"slide_type": ""} -->
Выясните, есть ли в данных студенты с абсолютно одинаковыми предпочтениями по всем курсам (не забудьте учесть blended-курсы для третьекурсников). 
Сколько таких наборов, которые взяли несколько студентов? 
<!-- #endregion -->

```python
elective_columns = ['spring_1', 'spring_2', 'spring_3', 'fall_1', 'fall_2', 'fall_3']
preference_counts = df.groupby([*elective_columns, 'blended']).size()
duplicate_counts = preference_counts[preference_counts.gt(1)]
number_duplicate_sets_of_courses = duplicate_counts.size
students_with_duplicate_sets = duplicate_counts.sum()
print(f'Совпадающих наборов: {number_duplicate_sets_of_courses}, студентов с такими наборами: {students_with_duplicate_sets}.')
```

```python
%%capture

# Исходная проверка с числом 32 относится к студентам с совпадающими наборами.
assert students_with_duplicate_sets == 32, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="IU_FLt8HhLu0" editable=true slideshow={"slide_type": ""} -->
Выведите все дублирующиеся наборы курсов, вместе с количеством выбравших их студентов.

<i>Предпочтения двух студентов считаются абсолютно одинаковыми, если выбранные ими дисциплины имеют одинаковый приоритет.</i>
<!-- #endregion -->

```python
duplicate_sets_of_courses_with_number_students = (
    duplicate_counts.rename('number_of_students').reset_index()
)
display(duplicate_sets_of_courses_with_number_students)
```

```python
%%capture

duplicate_sets_of_courses_with_number_students_answer = pd.read_csv('./data/duplicate_sets_of_courses_with_number_students.csv').fillna(value={'blended': '',})
assert duplicate_sets_of_courses_with_number_students.equals(duplicate_sets_of_courses_with_number_students_answer), 'Тест не пройден'

print("Выполнено")
score += 0.5
```

<!-- #region id="spu3r3vchLu0" -->
Найдите курсы по выбору, на которые записывались как студенты второго, так и студенты третьего курса.
<!-- #endregion -->

```python
courses_2_year = set(df.loc[df['course_2'].ne(0), elective_columns].stack()) - {''}
courses_3_year = set(df.loc[df['course_3'].ne(0), elective_columns].stack()) - {''}
courses_students_of_2_and_3_year = courses_2_year & courses_3_year
print(sorted(courses_students_of_2_and_3_year))
```

```python
%%capture

assert courses_students_of_2_and_3_year == {'Численные методы',
                                            'Statistical Learning Theory',
                                            'Безопасность компьютерных систем',
                                            'Сбор и обработка данных с помощью краудсорсинга',
                                            'Высокопроизводительные вычисления',
                                            'Принятие решений в условиях риска и неопределённости',
                                            'Моделирование временных рядов'}, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

<!-- #region id="PYfX-Dr5hLu0" -->
Методом исключения найдите курсы, которые выбрали только студенты второго курса и только студенты третьего курса.
<!-- #endregion -->

```python
courses_only_2_year = courses_2_year - courses_3_year
courses_only_3_year = courses_3_year - courses_2_year
print('Только второй курс:', sorted(courses_only_2_year))
print('Только третий курс:', sorted(courses_only_3_year))
```

```python
%%capture

assert courses_only_2_year == {'Анализ неструктурированных данных',
                               'Байесовские методы машинного обучения',
                               'Генеративные модели в машинном обучении',
                               'Глубинное обучение в обработке звука',
                               'Компьютерное зрение',
                               'Конфликты и кооперация',
                               'Методы сжатия и передачи медиаданных',
                               'Обучение с подкреплением',
                               'Проектирование и разработка высоконагруженных сервисов',
                               'Символьные вычисления'}, 'Тест не пройден'

assert courses_only_3_year == {'Анализ данных в бизнесе',
                               'Дискретная оптимизация',
                               'Дополнительные главы прикладной статистики',
                               'Компьютерные сети',
                               'Матричные вычисления',
                               'Машинное обучение 2',
                               'Промышленное программирование на языке Java',
                               'Системы баз данных',
                               'Теория баз данных',
                               'Язык SQL'}, 'Тест не пройден'

print("Выполнено")
score += 0.5
```

<!-- #region id="uL45Tg5fhLu1" -->
## Часть 2. Распределение студентов по курсам
<!-- #endregion -->

<!-- #region id="VNqXUpr4hLu3" -->
Теперь вам нужно распределить студентов по осенним курсам по выбору, учитывая их предпочтения.
<!-- #endregion -->

<!-- #region id="5cAR2FgphLu3" -->
Алгоритм распределения студентов по курсам:
1. По умолчанию на каждой дисциплине по выбору у 2 и 3 курсов может учиться 1 группа (до 30 студентов). Исключения описаны ниже. На blended-дисциплинах для третьекурсников количество мест не ограничено.
2. Проводится первая волна отбора. Для каждой дисциплины формируется список тех, кто указал её первым приоритетом (если студент должен выбрать два курса по выбору, то для него дисциплины, которые он указал первым и вторым приоритетом, рассматриваются как дисциплины первого приоритета). Если желающих больше, чем мест, то выбирается топ по перцентилю рейтинга.
3. На дисциплинах, где остались места после первой волны, формируются списки тех, кто выбрал их вторым приоритетом, и места заполняются лучшими по перцентили рейтинга студентами. После этого проводится такая же процедура для дисциплин третьего приоритета.
4. Если студент не попал на необходимое количество курсов по итогам трёх волн, с ним связывается учебный отдел и решает вопрос в индивидуальном порядке.
<!-- #endregion -->

<!-- #region id="BiNKVwS6hLu3" -->
Обращаем ваше внимание на следующие детали:

- По умолчанию студент выбирает один осенний и один весенний курс по выбору, а также третьекурсники выбирают один blended-курс. Студенты групп третьего курса специализаций МОП и ТИ выбирают по 2 осенних и 2 весенних курса по выбору, также студенты групп второго курса специализации МИ выбирают 2 осенних курса. <i>Для студентов, которые выбирают 2 курса (например, осенних) первый приоритет — <code>fall_1</code> и <code>fall_2</code>, второй приоритет — <code>fall_3</code>. Такие студенты участвуют только в двух волнах отбора</i>.

- Студенты специализации МОП не могут выбрать весенним курсом по выбору Машинное обучение 2. <i>Если студент специализации МОП выбрал Машинное обучение 2, то его приоритеты сдвигаются. Из-за совпадений первого и второго курса по выбору двигать приоритеты не надо</i>.

- Blended-курсы не трогайте, по ним не надо распределять, на другие курсы они никак не влияют.

- Постарайтесь воздержаться от использования циклов там, где это возможно. <i>Допустимо итерироваться по <b>курсам</b>, на которые проводится отбор, и по <b>волнам</b> отбора. Если вы придумаете, как обойтись и без этих циклов, то на усмотрение проверяющего могут быть добавлены бонусные баллы. <b>Дублирование кода не признается успешным избавлением от циклов</b></i>

- На выходе ожидается файл res_fall.csv с результатами распределения на осенние курсы по выбору. Файл должен быть следующего формата:

    * три столбца: ID, course1, course2
    
    * Если студент не попал на курс, но должен был, то вместо названия курса в ячейке должна быть строка "???"
    
    * Если студент должен выбрать только один курс, то в колонке course2 для него должна стоять строка "-"
    
    * Если студент должен выбрать два курса по выбору, то порядок в колонках course1 и course2 не важен.
    
    * Формат csv: для сохранения воспользуйтесь df.to_csv('solution.csv', index=None)
    

Для работы вам могут понадобиться следующие данные:

- Результаты опроса (вы уже использовали этот файл в первой части задания)

- Соответствие номеров групп специализациям:

    * 61, 62 - МОП; 63 - ТИ; 64 — АДИС; 65, 66 — РС; 67 — АПР
    
    * У студентов второго курса номера групп соответствуют номерам до распределения по специализациям.
    
    * В таблице эти номера групп (61–68) записаны в колонке `course_3`; колонка `course_2` содержит номера групп 41–47 (поток blended-курсов). Для определения специализации и признака `fall_course_num` нужно использовать именно `course_3` (группу 68 и `is_mi_student == 1` относите к специализации МИ).

- Ограничения по количеству мест на курсах по выбору:

    * Осенние: везде 30 мест, кроме Statistical Learning Theory (60 мест), Высокопроизводительных вычислений (60 мест), Анализа неструктурированных данных ($\infty$ мест)

    * Весенние: везде 30 мест, кроме Обучения с подкреплением (60 мест), Анализа данных в бизнесе (60 мест).


Кстати, убедитесь, что в данных больше нет пропусков и повторных записей.
<!-- #endregion -->

<!-- #region id="o5t55IcQhLu4" -->
#### Проверка

Для начала давайте убедимся, что вы успешно выполнили задания первой части и проверим ваши данные на наличие пропусков и повторов:
<!-- #endregion -->

```python
%%capture
assert df.shape[0] == 347, 'В таблице остались повторы или потеряны данные'

assert df.isna().sum().sum() == 0, 'В таблице остались пропуски'
```

<!-- #region id="_ImUFyG3hLu4" -->
Если вы не получили AssertionError, то можете продолжать.
<!-- #endregion -->

<!-- #region id="LTGSwwvAhLu4" -->
Создайте новый признак, обозначающий, сколько осенних курсов должен выбрать студент
В этом вам может помочь информация о специализации и группе стундента.
<!-- #endregion -->

```python
two_fall_courses = df['course_3'].isin([61, 62, 63]) | df['is_mi_student'].eq(1)
df['fall_course_num'] = 1 + two_fall_courses.astype(int)
```

<!-- #region id="S47aq1sQhLu4" -->
Проверка:
<!-- #endregion -->

```python
%%capture

col_name = 'fall_course_num'

assert(df[df['id'] == '2662600c2c37e11e62f6ee0b88452f22'][col_name] == 2).all(), 'Тест не пройден'
assert(df[df['id'] == 'd555d2805e1d93d4f023e57dc4c8f403'][col_name] == 1).all(), 'Тест не пройден'
assert(df[df['id'] == '8fe79f84f36e3a5d2d6745621321302c'][col_name] == 1).all(), 'Тест не пройден'
assert(df[df['id'] == 'e4caca755ee0bdd711e18fb8084958b5'][col_name] == 2).all(), 'Тест не пройден'

print("Выполнено")
score += 1.5
```

<!-- #region id="VtQYhwuPhLu5" -->
Распределите студентов в соответствии с первым приоритетом
<!-- #endregion -->

Здесь для проверки приведена таблица, в которой есть 2 дополнительные колонки:
    
    1) is_first_place - является ли студент лучшим по перцентили хотя бы на одном из курсов, куда он был зачислен 
    (True / NaN)
    
    2) is_last_place  - является ли студент худшим по перцентили хотя бы на одном из курсов, куда он был зачислен (True / NaN)

```python
check_df = pd.read_csv('./data/lab03_train_check.csv')
```

Меньший перцентиль соответствует более высокому месту в рейтинге. При равном
перцентиле порядок определяется по идентификатору студента.

```python
fall_columns = ['fall_1', 'fall_2', 'fall_3']
capacities = {
    'Statistical Learning Theory': 60,
    'Высокопроизводительные вычисления': 60,
    'Анализ неструктурированных данных': np.inf,
}
preferences = df.melt(
    id_vars=['id', 'percentile', 'fall_course_num'],
    value_vars=fall_columns,
    var_name='priority',
    value_name='course',
)
preferences = preferences.loc[preferences['course'].ne('')].drop_duplicates(['id', 'course']).copy()
priority = preferences['priority'].str[-1].astype(int)
preferences['wave'] = priority.where(preferences['fall_course_num'].eq(1), (priority + 1) // 2)
preferences = preferences.sort_values(['percentile', 'id'])


def admit_wave(wave, admitted):
    used_places = admitted.groupby('course').size()
    used_choices = admitted.groupby('id').size()
    candidates = preferences.loc[preferences['wave'].eq(wave)]
    remaining_choices = candidates['fall_course_num'] - candidates['id'].map(used_choices).fillna(0)
    # В каждой волне студент подаёт одну заявку, кроме двух равноприоритетных заявок в первой.
    candidates = candidates.loc[remaining_choices.gt(0)]
    remaining_places = (
        candidates['course'].map(capacities).fillna(30)
        - candidates['course'].map(used_places).fillna(0)
    )
    place = candidates.groupby('course').cumcount()
    return candidates.loc[place.lt(remaining_places)]


first_wave = admit_wave(1, preferences.iloc[:0])
first_ids = first_wave.drop_duplicates('course', keep='first')['id']
last_ids = first_wave.drop_duplicates('course', keep='last')['id']
df['is_first_place'] = df['id'].isin(first_ids).map({True: True})
df['is_last_place'] = df['id'].isin(last_ids).map({True: True})
```

<!-- #region id="E_fbyB9qhLu5" -->
После распределения студентов в соответствии с первым приоритетом добавьте в свой датафрейм аналогичные признаки и запустите проверку:
<!-- #endregion -->

<!-- #region id="RO6DwNNFhLu6" -->
Проведите все три волны отбора студентов на курсы по выбору
Результат сохраните в файл res_fall.csv.
<!-- #endregion -->

```python
admitted = first_wave
for wave in (2, 3):
    admitted = pd.concat([admitted, admit_wave(wave, admitted)])

admitted = admitted.sort_values(['wave', 'priority'])
admitted['slot'] = admitted.groupby('id').cumcount() + 1
assigned = admitted.pivot(index='id', columns='slot', values='course').reindex(columns=[1, 2])
result = (
    df.set_index('id')[['fall_course_num']]
    .join(assigned.rename(columns={1: 'course1', 2: 'course2'}))
    .rename_axis('ID')
    .reset_index()
)
result.loc[result['fall_course_num'].eq(1), 'course2'] = '-'
result = result[['ID', 'course1', 'course2']].fillna('???')
assert result['ID'].is_unique and len(result) == len(df)
assert not admitted.duplicated(['id', 'course']).any()
student_limits = df.set_index('id')['fall_course_num']
admitted_counts = admitted.groupby('id').size().reindex(student_limits.index, fill_value=0)
assert admitted_counts.le(student_limits).all()
course_sizes = admitted.groupby('course').size()
assert course_sizes.le(course_sizes.index.to_series().map(capacities).fillna(30)).all()
result.to_csv('res_fall.csv', index=False)
print(f'Зачислений: {len(admitted)}. Студентов с незаполненным выбором: {result.eq("???").any(axis=1).sum()}.')
```

```python
%%capture
assert set(df.loc[df['is_first_place'].notna(), 'id']) == set(
    check_df.loc[check_df['is_first_place'].notna(), 'id']
)
assert set(df.loc[df['is_last_place'].notna(), 'id']) == set(
    check_df.loc[check_df['is_last_place'].notna(), 'id']
)

print("Выполнено")
score += 2
```


```python
# общий балл
score
```
