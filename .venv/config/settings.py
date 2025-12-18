# config/settings.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def get_llm():
    """Возвращает LLM из LangChain. Поддерживает OpenAI и Google."""
    openai_key = os.getenv("OPENAI_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")

    if openai_key:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_key)
    elif google_key:
        return ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=google_key)
    else:
        raise ValueError("Не найден API-ключ. Укажите OPENAI_API_KEY или GOOGLE_API_KEY в .env")