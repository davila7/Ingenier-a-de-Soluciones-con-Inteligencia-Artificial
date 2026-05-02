"""
IL2.3: Planificación Básica con LangChain
========================================
Ejemplo de cómo un agente LangChain puede planificar y ejecutar pasos simples usando una herramienta.
"""

# Requiere: pip install langchain langchain-openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
import os

load_dotenv()

# Herramienta personalizada: pasos para preparar café
@tool
def pasos_cafe(consulta: str) -> str:
    """Devuelve los pasos para preparar café."""
    return "1. Calentar agua\n2. Añadir café al filtro\n3. Verter agua caliente\n4. Servir en una taza"

tools = [pasos_cafe]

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
    system_prompt="Eres un asistente útil."
)

if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Planificación con LangChain:")
    result = agent.invoke({"messages": [{"role": "user", "content": "¿Cuáles son los pasos para preparar café?"}]})
    print(result["messages"][-1].content)
