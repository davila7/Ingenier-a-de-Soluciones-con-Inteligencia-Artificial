"""
IL2.3: Planificación con LangChain
=================================
Ejemplo de cómo un agente LangChain puede planificar y ejecutar pasos usando herramientas.
"""

# Requiere: pip install langchain langchain-openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
import os

load_dotenv()

# Herramienta personalizada: suma
@tool
def calculadora(expresion: str) -> str:
    """Realiza sumas y operaciones matemáticas simples."""
    try:
        return str(eval(expresion))
    except Exception:
        return "Error en la operación"

tools = [calculadora]

# Inicializa el LLM
llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("GITHUB_TOKEN"),
    model="gpt-4o",
    temperature=0
)

agent = create_agent(
    llm,
    tools,
    system_prompt="Eres un asistente útil que puede realizar operaciones matemáticas."
)

if __name__ == "__main__":
    print("Planificación y ejecución con LangChain:")
    result = agent.invoke({"messages": [{"role": "user", "content": "¿Cuánto es 15 + 27?"}]})
    print(result["messages"][-1].content)
