import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

def limpar_json(texto: str) -> str:
    limpo = texto.strip()
    if limpo.startswith("```"):
        linhas = limpo.splitlines()
        linhas = [linha for linha in linhas if not linha.strip().startswith("```")]
        limpo = "\n".join(linhas).strip()
    return limpo

def executar_tarefa(tarefa: str, texto: str) -> str:
    instrucoes_por_tarefa = {
        "resumir": (
            "Resuma o texto em no máximo 3 tópicos curtos, preservando apenas fatos explícitos."
        ),
        "classificar_urgencia": (
            "Classifique a urgência do texto como BAIXA, MEDIA ou ALTA e justifique em 1 frase."
        ),
        "extrair_json": (
            "Extraia os pontos principais em JSON válido com as chaves: "
            "'assunto', 'entidades_citadas' (lista) e 'acao_sugerida'. "
            "Responda APENAS com o JSON puro, sem markdown."
        ),
    }

    if tarefa not in instrucoes_por_tarefa:
        raise ValueError(f"Tarefa desconhecida: {tarefa}")

    resposta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=texto,
        config=types.GenerateContentConfig(
            system_instruction=instrucoes_por_tarefa[tarefa],
            temperature=0.1,
        ),
    )
    return resposta.text or ""

trecho_exemplo = (
    "O protocolo institucional 12B orienta reavaliar os sinais vitais a cada 30 minutos "
    "em pacientes em observação após administração do fármaco alfa, registrando qualquer "
    "alteração de pressão arterial no prontuário eletrônico."
)

print("RESUMO:\n", executar_tarefa("resumir", trecho_exemplo))
print("\nURGÊNCIA:\n", executar_tarefa("classificar_urgencia", trecho_exemplo))

raw_json = executar_tarefa("extrair_json", trecho_exemplo)
dados_json = json.loads(limpar_json(raw_json))
print("\nJSON PARSEADO:\n", dados_json)