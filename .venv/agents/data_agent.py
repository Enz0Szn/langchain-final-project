# agents/data_agent.py

import os
import tempfile
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import get_llm


def _extract_column(query: str, df: pd.DataFrame) -> str:
    """
    Извлекает имя столбца из запроса с использованием словаря синонимов.
    Приоритет: числовые столбцы, если запрос содержит слова типа "средн", "сумма", "макс".
    """
    # Проверяем, содержит ли запрос ключевые слова, связанные с данными
    data_keywords = [
        'зарплата', 'доход', 'оклад', 'возраст', 'продажи', 'квартал', 'сотрудник', 'отдел',
        'средн', 'сумма', 'итого', 'общая', 'всего', 'макс', 'мин', 'сколько строк'
    ]
    query_lower = query.lower()
    has_data_keyword = any(kw in query_lower for kw in data_keywords)

    if not has_data_keyword:
        print(f"[DEBUG] Запрос не содержит ключевых слов данных. Возвращаем None.")
        return ""  # или None, но тогда нужно обработать в вызывающем коде

    synonyms = {
        'age': ['возраст', 'лет', 'старше', 'младше', 'год', 'возраст сотрудника'],
        'salary': ['зарплата', 'доход', 'оклад', 'заработная плата', 'выплата', 'зп', 'зарплату', 'зарплаты', 'зарплатой', 'зарплатам', 'зарплатами'],
        'sales_q1': ['продажи q1', 'q1', 'первый квартал', 'квартал 1'],
        'sales_q2': ['продажи q2', 'q2', 'второй квартал', 'квартал 2'],
        'sales_q3': ['продажи q3', 'q3', 'третий квартал', 'квартал 3'],
        'sales_q4': ['продажи q4', 'q4', 'четвертый квартал', 'квартал 4'],
        'employee': ['сотрудник', 'имя', 'фамилия', 'работник', 'сотрудника', 'сотруднику', 'сотрудников', 'сотрудникам', 'сотрудниками'],
        'department': ['отдел', 'департамент', 'подразделение'],
    }

    print(f"[DEBUG] Запрос: '{query}'")

    # Определяем, является ли запрос числовым (среднее, сумма, макс)
    is_numeric_query = any(kw in query_lower for kw in ["средн", "сумма", "итого", "общая", "всего", "макс", "мин", "сколько строк"])

    # Поиск по синонимам
    for col in df.columns:
        if col in synonyms:
            for word in synonyms[col]:
                if word in query_lower:
                    # Если запрос численный, и столбец числовой — выбираем его
                    if is_numeric_query and col in df.select_dtypes(include='number').columns.tolist():
                        print(f"[DEBUG] Найден синоним '{word}' для числового столбца '{col}'")
                        return col
                    # Если запрос не численный или столбец не числовой — выбираем его
                    else:
                        print(f"[DEBUG] Найден синоним '{word}' для столбца '{col}'")
                        return col

    # Прямое совпадение с именем столбца
    for col in df.columns:
        if col.lower() in query_lower:
            print(f"[DEBUG] Найдено прямое совпадение с '{col}'")
            return col

    # Fallback: первый числовой столбец (если запрос численный)
    if is_numeric_query:
        num_cols = df.select_dtypes(include='number').columns.tolist()
        if num_cols:
            print(f"[DEBUG] Fallback (числовой запрос): выбран первый числовой столбец '{num_cols[0]}'")
            return num_cols[0]

    # Fallback: первый столбец вообще
    first_col = df.columns[0] if len(df.columns) > 0 else ""
    print(f"[DEBUG] Fallback: выбран первый столбец '{first_col}'")
    return first_col

def _get_csv_info(df: pd.DataFrame) -> str:
    """Возвращает информацию о структуре CSV: строки, столбцы, пример."""
    return (
        f"Данные содержат {len(df)} строк и {len(df.columns)} столбцов.\n"
        f"Столбцы: {', '.join(df.columns.tolist())}.\n"
        f"Пример данных:\n{df.head(2).to_dict()}"
    )


def _query_csv(df: pd.DataFrame, query: str) -> str:
    """
    Выполняет агрегацию (среднее, сумма, макс/мин) по столбцу из запроса.
    Перед этим — принудительно конвертирует все возможные столбцы в числовой тип.
    """
    target_col = _extract_column(query, df)
    print(f"[DEBUG] Выбранный столбец: '{target_col}'")

    if not target_col or target_col not in df.columns:
        # Если столбец не найден, проверяем, содержит ли запрос ключевые слова
        data_keywords = [
            'зарплата', 'доход', 'оклад', 'возраст', 'продажи', 'квартал', 'сотрудник', 'отдел',
            'средн', 'сумма', 'итого', 'общая', 'всего', 'макс', 'мин', 'сколько строк'
        ]
        query_lower = query.lower()
        has_data_keyword = any(kw in query_lower for kw in data_keywords)

        if not has_data_keyword:
            return f"Запрос '{query}' не связан с данными в файле. Пожалуйста, задайте вопрос, связанный с содержимым CSV."
        else:
            return f"Не удалось определить столбец для запроса: '{query}'. Доступные столбцы: {list(df.columns)}"

    # Принудительная конвертация потенциально числовых столбцов
    for col in df.columns:
        if df[col].dtype == 'object':
            # Пытаемся преобразовать в число; ошибки → NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')

    num_cols = df.select_dtypes(include='number').columns.tolist()
    if not num_cols:
        return "В данных отсутствуют числовые столбцы для анализа."

    # Убираем NaN перед агрегацией
    series = df[target_col].dropna()
    if series.empty:
        return f"Столбец '{target_col}' не содержит числовых данных."

    query_lower = query.lower()

    try:
        if "средн" in query_lower:
            return f"Среднее значение '{target_col}': {series.mean():.2f}"
        elif any(kw in query_lower for kw in ["сумма", "итого", "общая", "всего"]):
            return f"Сумма '{target_col}': {series.sum():.2f}"
        elif "макс" in query_lower:
            return f"Максимальное значение '{target_col}': {series.max()}"
        elif "мин" in query_lower:
            return f"Минимальное значение '{target_col}': {series.min()}"
        elif any(kw in query_lower for kw in ["сколько строк", "всего строк", "количество записей"]):
            return f"Всего строк: {len(df)}"
        else:
            # По умолчанию — краткий анализ
            return (
                f"Анализ столбца '{target_col}':\n"
                f"● Среднее: {series.mean():.2f}\n"
                f"● Максимум: {series.max()}\n"
                f"● Минимум: {series.min()}\n"
                f"● Сумма: {series.sum():.2f}"
            )
    except Exception as e:
        return f"Ошибка при вычислении: {str(e)}"

def run_data_agent(uploaded_file, user_query: str) -> str:
    """
    Основная функция обработки запроса пользователя.
    Поддерживает:
      - загрузку CSV (UTF-8 / cp1251),
      - информационные и аналитические запросы,
      - генерацию ответа через LLM.
    """
    if not uploaded_file or not user_query.strip():
        return "Пожалуйста, загрузите CSV-файл и введите запрос."

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        # --- Чтение CSV ---
        df = None
        try:
            df = pd.read_csv(tmp_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(tmp_path, encoding='cp1251')
            except Exception as e:
                return f"Ошибка чтения файла: {str(e)}. Убедитесь, что это валидный CSV в кодировке UTF-8 или Windows-1251."

        if df is None or df.empty:
            return "Файл пуст или не содержит данных."

        # --- Выбор действия ---
        query_lower = user_query.lower()
        if any(kw in query_lower for kw in ["загрузи", "информация", "описание", "покажи", "пример", "структура"]):
            tool_output = _get_csv_info(df)
        else:
            tool_output = _query_csv(df, user_query)

        # --- Генерация ответа через LLM ---
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "Вы — профессиональный аналитик данных. "
                "На основе предоставленных результатов анализа CSV-файла дайте краткий, точный и полезный ответ на запрос пользователя. "
                "Не повторяйте данные дословно. Формулируйте выводы ясно. "
                "Если результат анализа указывает, что запрос не связан с данными, ответьте вежливо, что вы не можете ответить на этот вопрос."
            )),
            ("human",
             "Результаты анализа данных:\n{data}\n\nЗапрос пользователя: {query}")
        ])

        llm = get_llm()
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"data": tool_output, "query": user_query})
        return response

    except Exception as e:
        return f"Внутренняя ошибка: {str(e)}"
    finally:
        # Удаляем временный файл
        try:
            os.unlink(tmp_path)
        except Exception:
            pass