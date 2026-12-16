# ФИО: Задоянная Анастасия Андреевна
# Группа: 252БИ
# Описательная статистика собственного датасета

import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

print('Dataset')
ds = pd.read_csv('gym.csv')  # Загружаем исходный датасет
print(ds.head())  # Выводим первые 5 строк
print(ds.shape)  # Определяем количество строк и столбцов
print(ds.columns)  # Выводим названия столбцов
ds.info()  # Проверяем типы данных
print(ds.isna().sum())  # Проверяем наличие пропусков
print(ds.duplicated().sum())  # Проверяем наличие дубликатов
print('\n')

print('Descriptive statistics')
print(ds[['Age', 'Weight (kg)', 'Calories_Burned']].describe())  # Выводим описательную статистику
print('\n')

print('Additional descriptive statistics')
data = ds[['Age', 'Weight (kg)', 'Calories_Burned']]  # Выбираем исследуемые признаки
print(data.mode())  # Вычисляем моду
print(data.var())  # Вычисляем выборочную дисперсию
print(data.max() - data.min())  # Вычисляем размах
print(data.quantile(0.75) - data.quantile(0.25))  # Вычисляем межквартильный размах
print('\n')

print('Descriptive statistics by gender')
print(ds.groupby('Gender')[['Age', 'Weight (kg)', 'Calories_Burned']].mean())  # Вычисляем средние значения по группам
print(ds.groupby('Gender')[['Age', 'Weight (kg)', 'Calories_Burned']].median())  # Вычисляем медианы по группам
print(ds.groupby('Gender')[['Age', 'Weight (kg)', 'Calories_Burned']].std())  # Вычисляем стандартные отклонения по группам
print('\n')

print('Contingency table')
table1 = pd.crosstab(ds['Gender'], ds['Workout_Type'])  # Строим таблицу сопряжённости
print(table1)  # Выводим таблицу сопряжённости
print(pd.crosstab(ds['Gender'], ds['Workout_Type'], margins=True))  # Выводим таблицу с итоговыми значениями
print('\n')

print('Relative frequencies')
percent1 = pd.crosstab(ds['Gender'], ds['Workout_Type'], normalize='index') * 100  # Вычисляем относительные частоты в процентах
print(percent1.round(2))  # Выводим результат с округлением до двух знаков
print('\n')

print('Experience level and workout type')
table2 = pd.crosstab(ds['Experience_Level'], ds['Workout_Type'])  # Строим таблицу сопряжённости
print(table2)  # Выводим абсолютные частоты
print(pd.crosstab(ds['Experience_Level'], ds['Workout_Type'],
                  margins=True))  # Выводим таблицу с итоговыми значениями
percent2 = pd.crosstab(ds['Experience_Level'], ds['Workout_Type'],
                       normalize='index') * 100  # Вычисляем относительные частоты
print(percent2.round(2))  # Выводим проценты с округлением
print('\n')

print('Correlation analysis')
data_corr = ds[['Weight (kg)', 'Height (m)',
                'Session_Duration (hours)',
                'Avg_BPM', 'Calories_Burned']]  # Выбираем количественные признаки
corr = data_corr.corr(method='pearson')  # Вычисляем коэффициенты корреляции Пирсона
print(corr.round(3).to_string())  # Выводим корреляционную матрицу
print('\n')

print('Normality test')
men = ds[ds['Gender'] == 'Male']['Weight (kg)']  # Формируем выборку мужчин
women = ds[ds['Gender'] == 'Female']['Weight (kg)']  # Формируем выборку женщин
alpha = 0.05  # Устанавливаем уровень значимости
# H0: распределение веса нормальное
# H1: распределение веса отличается от нормального
shapiro_men = stats.shapiro(men)  # Проверяем нормальность веса мужчин
shapiro_women = stats.shapiro(women)  # Проверяем нормальность веса женщин
print('Men:', shapiro_men.pvalue)  # Выводим p-value для мужчин
print('Women:', shapiro_women.pvalue)  # Выводим p-value для женщин
if shapiro_men.pvalue < alpha:
    print('Мужчины: H0 отвергается')
else:
    print('Мужчины: нет оснований отвергать H0')
if shapiro_women.pvalue < alpha:
    print('Женщины: H0 отвергается')
else:
    print('Женщины: нет оснований отвергать H0')
print('\n')

print('Mann-Whitney U test')
# H0: распределения веса мужчин и женщин одинаковы
# H1: распределения веса мужчин и женщин различаются
mann_whitney = stats.mannwhitneyu(men, women, alternative='two-sided')  # Проверяем гипотезу
print('Statistic:', mann_whitney.statistic)  # Выводим статистику критерия
print('p-value:', mann_whitney.pvalue)  # Выводим p-value
if mann_whitney.pvalue < alpha:
    print('H0 отвергается в пользу H1')
    print('Распределения веса мужчин и женщин статистически значимо различаются')
else:
    print('Нет оснований отвергать H0')
    print('Статистически значимые различия не выявлены')
print('\n')

print('Levene test')
# H0: дисперсии веса мужчин и женщин равны
# H1: дисперсии веса мужчин и женщин различаются
levene = stats.levene(men, women, center='median')  # Проверяем равенство дисперсий
print('Statistic:', levene.statistic)  # Выводим статистику критерия
print('p-value:', levene.pvalue)  # Выводим p-value
if levene.pvalue < alpha:
    print('H0 отвергается в пользу H1')
    print('Дисперсии статистически значимо различаются')
else:
    print('Нет оснований отвергать H0')
    print('Статистически значимые различия дисперсий не выявлены')
print('\n')

print('Welch test')
# H0: средние значения веса мужчин и женщин равны
# H1: средние значения веса мужчин и женщин различаются
welch = stats.ttest_ind(men, women, equal_var=False)  # Проверяем равенство средних
print('Statistic:', welch.statistic)  # Выводим статистику критерия
print('p-value:', welch.pvalue)  # Выводим p-value
if welch.pvalue < alpha:
    print('H0 отвергается в пользу H1')
    print('Средний вес мужчин и женщин статистически значимо различается')
else:
    print('Нет оснований отвергать H0')
    print('Статистически значимые различия средних не выявлены')
print('\n')

print('Visualization')
ds['Age'].plot(kind='hist', bins=10, edgecolor='black')  # Строим гистограмму возраста
plt.title('Age distribution')  # Добавляем название графика
plt.xlabel('Age')  # Подписываем ось X
plt.ylabel('Frequency')  # Подписываем ось Y
plt.show()  # Отображаем график

percent1.plot(kind='bar', rot=0)  # Строим столбчатую диаграмму
plt.title('Workout preferences by gender')  # Добавляем название графика
plt.xlabel('Gender')  # Подписываем ось X
plt.ylabel('Percentage (%)')  # Подписываем ось Y
plt.legend(title='Workout type', bbox_to_anchor=(1, 1))  # Размещаем легенду справа
plt.tight_layout()  # Корректируем расположение элементов графика
plt.show()  # Отображаем график

ds.boxplot(column='Weight (kg)', by='Gender')  # Строим диаграмму размаха веса
plt.title('Weight distribution by gender')  # Добавляем название графика
plt.suptitle('')  # Убираем автоматический заголовок
plt.xlabel('Gender')  # Подписываем ось X
plt.ylabel('Weight (kg)')  # Подписываем ось Y
plt.show()  # Отображаем график

ds.plot(kind='scatter', x='Session_Duration (hours)',
        y='Calories_Burned')  # Строим диаграмму рассеяния
plt.title('Session duration and calories burned')  # Добавляем название графика
plt.xlabel('Session duration (hours)')  # Подписываем ось X
plt.ylabel('Calories burned')  # Подписываем ось Y
plt.show()  # Отображаем график

weight_range = (ds['Weight (kg)'].min(), ds['Weight (kg)'].max())  # Определяем общий диапазон веса
plt.hist(men, bins=20, range=weight_range, alpha=0.5, label='Male')  # Строим гистограмму веса мужчин
plt.hist(women, bins=20, range=weight_range, alpha=0.5, label='Female')  # Строим гистограмму веса женщин
plt.xlabel('Weight (kg)')  # Подписываем ось X
plt.ylabel('Frequency')  # Подписываем ось Y
plt.title('Weight distribution by gender')  # Добавляем название графика
plt.legend()  # Добавляем легенду
plt.show()  # Отображаем график

# Итоговые выводы:
# 1. Датасет содержит 973 наблюдения и 15 столбцов.
# 2. Пропущенные значения и дубликаты отсутствуют.
# 3. Средний возраст посетителей составляет 38,68 года.
# 4. Средний вес посетителей составляет 73,85 кг.
# 5. Средний расход калорий составляет 905,42 ккал.
# 6. Вес мужчин характеризуется большим разбросом,
#    чем вес женщин.
# 7. Предпочтения мужчин и женщин в выборе тренировок
#    достаточно похожи.
# 8. Начинающие чаще выбирают кардио, спортсмены среднего
#    уровня — силовые тренировки, продвинутые — йогу.
# 9. Между продолжительностью тренировки и расходом
#    калорий наблюдается сильная прямая линейная связь
#    (коэффициент корреляции Пирсона равен 0,908).
# 10. По результатам теста Шапиро-Уилка распределения
#     веса мужчин и женщин отличаются от нормального.
# 11. По результатам критерия Манна-Уитни распределения
#     веса мужчин и женщин статистически значимо различаются.
# 12. Тест Левена показал, что дисперсии веса мужчин
#     и женщин статистически значимо различаются.
# 13. Тест Уэлча показал, что средние значения веса
#     мужчин и женщин статистически значимо различаются.
# 14. Тест Стьюдента не применялся, поскольку гипотеза
#     о равенстве дисперсий была отвергнута.
#     Основным критерием выбран критерий Манна-Уитни
#     из-за ненормальности распределений.
#     Тест Уэлча использован для дополнительного сравнения
#     средних с учётом большого объёма выборок.
# 15. Уровень значимости всех статистических проверок
#     составляет 0,05.