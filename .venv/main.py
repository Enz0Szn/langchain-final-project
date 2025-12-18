# main.py
import streamlit as st
from agents.data_agent import run_data_agent
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="DataInsight — AI-анализ CSV", layout="wide")
st.title("🔍 DataInsight: Анализ CSV с помощью ИИ")
st.caption("Загрузите CSV-файл и задайте вопрос на естественном языке")

# Инициализация истории диалога
if "messages" not in st.session_state:
    st.session_state.messages = []

# Загрузка файла
uploaded_file = st.file_uploader("Загрузите CSV-файл", type=["csv"])

# Отображение истории
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Ввод запроса
if prompt := st.chat_input("Например: Какой средний возраст клиентов?"):
    if not uploaded_file:
        st.error("Сначала загрузите CSV-файл!")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        with st.spinner("Анализирую данные..."):
            try:
                response = run_data_agent(uploaded_file, prompt)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.chat_message("assistant").write(response)
            except Exception as e:
                error_msg = f"Ошибка: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                logging.error(error_msg)