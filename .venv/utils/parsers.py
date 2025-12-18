# utils/parsers.py
from langchain_core.output_parsers import StrOutputParser

# Простой парсер — строка
def get_string_output_parser():
    return StrOutputParser()