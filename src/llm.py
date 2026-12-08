from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "qwen/qwen3.8-27b"

def get_llm():
    llm = ChatGroq(
        model = MODEL_NAME,
        temperature=0,
        max_retries=2
    )

    print(f"Groq LLM initialized: {MODEL_NAME}")\

    return llm