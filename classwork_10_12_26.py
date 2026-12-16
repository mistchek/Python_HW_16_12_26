# ФИО: Задоянная Анастасия Андреевна
# Группа: 252БИ
# Аудиторная работа. Очистка датасета

import pandas as pd
print('Датасет')
ds = pd.read_csv("dirty_customers.csv") # Загружаем исходный датасет
print(ds.head()) # Выводим первые 5 строк
print(ds.shape) # Определяем количество строк и столбцов
print(ds.columns) # Выводим названия столбцов
ds.info()  # Проверяем типы данных и количество непустых значений
print('\n')

print('Id')
print(ds.duplicated().sum())  # Проверяем количество полных дубликатов
ds = ds.drop_duplicates()  # Удаляем полные дубликаты
print(ds.shape)  # Проверяем размер датасета
print(ds['customer_id'].dtype)  # Проверяем тип данных ID
print(ds['customer_id'].isna().sum())  # Проверяем наличие пропусков
print(ds['customer_id'].duplicated().sum())  # Проверяем уникальность ID
print((ds['customer_id'] <= 0).sum())  # Проверяем наличие неположительных ID
print('\n')

print('Full_name')
print(ds['full_name'].isna().sum()) # Проверяем наличие пропусков
print(ds['full_name'].unique()) # Выводим уникальные значения
ds['full_name'] = ds['full_name'].str.strip() # Удаляем пробелы в начале и конце имени
ds['full_name'] = ds['full_name'].str.replace(r'\s+', ' ', regex=True)  # Заменяем лишние пробельные символы одним пробелом
ds['full_name'] = ds['full_name'].str.title() # Приводим первую букву каждого слова к верхнему регистру
print(ds['full_name'].unique()) # Проверяем результат очистки имён
# Восстанавливаем обрезанные фамилии
ds['full_name'] = ds['full_name'].replace({
    'Alice Johnso': 'Alice Johnson',
    'Bob Smit': 'Bob Smith',
    'Carol Whit': 'Carol White',
    'David Brow': 'David Brown',
    'Eve Davi': 'Eve Davis',
    'Frank Mille': 'Frank Miller',
    'Grace Wilso': 'Grace Wilson',
    'Hank Moor': 'Hank Moore',
    'Ivy Taylo': 'Ivy Taylor',
    'Jack Anderso': 'Jack Anderson'
})
print(ds['full_name'].unique()) # Проверяем результат очистки имён
print('\n')

print('Age')
print(ds['age'].unique())  # Выводим уникальные значения возраста
ds['age'] = pd.to_numeric(ds['age'], errors='coerce')  # Преобразуем возраст в числа
print(ds[(ds['age'] < 0) | (ds['age'] > 130)]
      [['customer_id', 'full_name', 'age']])  # Выводим некорректный возраст
ds.loc[(ds['age'] < 0) | (ds['age'] > 130), 'age'] = pd.NA  # Устраняем некорректный возраст
ds['age'] = ds['age'].ffill()  # Заполняем пропуски предыдущим корректным возрастом
print((ds['age'] % 1 != 0).sum())  # Проверяем наличие дробных значений
ds['age'] = ds['age'].astype('int64')  # Приводим возраст к целочисленному типу
print(ds['age'].min())  # Проверяем минимальный возраст
print(ds['age'].max())  # Проверяем максимальный возраст
print(ds['age'].isna().sum())  # Проверяем наличие пропусков
print('\n')

print('email')
print(ds['email'].isna().sum()) # Проверяем количество пропущенных значений
print(ds[ds['email'].isin(['?', '-', 'none'])]
      [['customer_id', 'email']]) # Выводим некорректные значения
ds['email'] = ds['email'].replace(['?', '-', 'none'], 'unknown') # Заменяем некорректные значения на unknown
ds['email'] = ds['email'].fillna('unknown') # Заменяем пропущенные значения на unknown
print(ds['email'].isna().sum()) # Проверяем, остались ли пропуски
print(ds[ds['email'] == 'unknown']
      [['customer_id', 'full_name', 'email']]) # Выводим клиентов с неизвестной электронной почтой
print(ds[(ds['email'].str.count('@') != 1) &
         (ds['email'] != 'unknown')][['customer_id', 'email']]) # Проверяем количество символов @ в электронной почте
ds.loc[(ds['email'].str.count('@') != 1) &
       (ds['email'] != 'unknown'), 'email'] = 'unknown'  # Заменяем некорректные адреса
print('\n')

print('order amount')
print(ds['order_amount'].dtype)  # Проверяем тип данных
print(ds['order_amount'].isna().sum())  # Проверяем количество пропусков
print(ds['order_amount'].unique())  # Выводим уникальные значения
ds['order_amount'] = pd.to_numeric(ds['order_amount'], errors='coerce')  # Преобразуем в числа
print(ds['order_amount'].describe())  # Выводим описательную статистику
ds['order_amount'] = ds['order_amount'].fillna(0)  # Заменяем пропуски на 0
ds['order_amount'] = ds['order_amount'].replace(
    [-250.0, 1000000.0], 0)  # Заменяем ошибочные суммы на 0
print(ds['order_amount'].min())  # Проверяем минимальную сумму
print(ds['order_amount'].max())  # Проверяем максимальную сумму
print(ds['order_amount'].isna().sum())  # Проверяем наличие пропусков
print(ds['order_amount'].dtype)  # Проверяем итоговый тип данных
print('\n')

print('account_status')
# Анализ и очистка статуса аккаунта
print(ds['account_status'].unique())  # Выводим уникальные значения
print(ds['account_status'].isna().sum())  # Проверяем наличие пропусков
ds['account_status'] = ds['account_status'].str.strip()  # Удаляем крайние пробелы
ds['account_status'] = ds['account_status'].str.lower()  # Приводим к нижнему регистру
print(ds['account_status'].unique())  # Проверяем результат очистки
print(ds['account_status'].isna().sum())  # Проверяем наличие пропусков
print('\n')

print('country')
# Анализ и очистка названий стран
print(ds['country'].unique())  # Выводим уникальные значения
print(ds['country'].isna().sum())  # Проверяем наличие пропусков
ds['country'] = ds['country'].str.strip()  # Удаляем крайние пробелы
ds['country'] = ds['country'].replace({
    'USA': 'United States',
    'usa': 'United States',
    'U.S.A.': 'United States',
    'UK': 'United Kingdom',
    'uk': 'United Kingdom'
})  # Приводим названия стран к единому формату
print(ds['country'].unique())  # Проверяем результат очистки
print(ds['country'].isna().sum())  # Проверяем наличие пропусков
print('\n')

print('signup_date')
# Анализ и очистка даты регистрации
print(ds['signup_date'].head(20))  # Изучаем форматы дат
print(ds['signup_date'].dtype)  # Проверяем тип данных
print(ds['signup_date'].isna().sum())  # Проверяем наличие пропусков
dates = ds['signup_date'].copy()  # Сохраняем исходные даты
ds['signup_date'] = pd.to_datetime(dates, format='%Y-%m-%d', errors='coerce')  # Год-месяц-день
ds['signup_date'] = ds['signup_date'].fillna(
    pd.to_datetime(dates, format='%d-%m-%Y', errors='coerce'))  # День-месяц-год
ds['signup_date'] = ds['signup_date'].fillna(
    pd.to_datetime(dates, format='%m/%d/%Y', errors='coerce'))  # Месяц/день/год
ds['signup_date'] = ds['signup_date'].fillna(
    pd.to_datetime(dates, format='%B %d, %Y', errors='coerce'))  # Месяц словами
print(ds['signup_date'].head(20))  # Проверяем результат очистки
print(ds['signup_date'].isna().sum())  # Проверяем наличие пропусков
print(ds['signup_date'].dtype)  # Проверяем итоговый тип данных
print(ds['signup_date'].min())  # Проверяем самую раннюю дату
print(ds['signup_date'].max())  # Проверяем самую позднюю дату
print('\n')

print('notes')
print(ds['notes'].unique())  # Выводим уникальные значения
print(ds['notes'].isna().sum())  # Проверяем количество пропусков
ds['notes'] = ds['notes'].str.strip()  # Удаляем крайние пробелы
ds['notes'] = ds['notes'].replace({
    'ReciÃ©ved partial refund': 'Received partial refund',
    'Café latte discount applied': 'Cafe latte discount applied',
    'México office follow-up': 'Mexico office follow-up',
    'lorem ipsum dolor sit amet': 'unknown',
    'sample': 'unknown',
    'test': 'unknown',
    '�� corrupted note �': 'unknown'
})  # Исправляем некорректные примечания
ds['notes'] = ds['notes'].fillna('unknown')  # Заполняем пропуски
ds.loc[ds['notes'].str.startswith('urgent'), 'notes'] = 'Urgent escalation'  # Восстанавливаем повреждённый текст
print(ds['notes'].unique())  # Проверяем результат очистки
print(ds['notes'].isna().sum())  # Проверяем наличие пропусков
print('\n')

print('unused_flag')
print(ds['unused_flag'].isna().sum())  # Проверяем количество пропусков
print(ds['unused_flag'].isna().all())  # Проверяем, все ли значения отсутствуют
ds = ds.drop(columns=['unused_flag'])  # Удаляем пустой столбец
print(ds.columns)  # Проверяем оставшиеся столбцы
print(ds.shape)  # Проверяем размер датасета
print('\n')

print('region')
print(ds['region'].unique())  # Выводим уникальные значения
print(ds['region'].isna().sum())  # Проверяем количество пропусков
print(ds['region'].value_counts())  # Проверяем распределение клиентов по регионам
print('\n')

print('final_check')
print(ds.shape)  # Проверяем размер датасета
print(ds.isna().sum())  # Проверяем пропуски во всех столбцах
print(ds.duplicated().sum())  # Проверяем наличие дубликатов
print(ds.dtypes)  # Проверяем итоговые типы данных
print(ds.head(10).to_string())  # Выводим первые 10 строк со всеми столбцами
print('\n')

print('save_clean_ds')
ds.to_csv('clean_customers.csv', index=False)  # Сохраняем очищенный датасет
