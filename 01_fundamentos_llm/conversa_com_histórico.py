from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

historico: list[types.Content] = []

def conversar(mensagem_user: str) -> str:
    historico.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=mensagem_user)]
        )
    )

    resposta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=historico,
        config=types.GenerateContentConfig(
            system_instruction="Você é um assistente técnico direto e conciso.",
            temperature=0.0
        )
    )

    texto_resposta = resposta.text or ""
    historico.append(
        types.Content(
            role="model",
            parts=[types.Part.from_text(text=texto_resposta)]
        )
    )

    return texto_resposta

print(conversar("Quero montar um protótipo de busca em PDFs médicos. Qual o primeiro passo?"))
print("---")
print(conversar("E qual problema acontece se eu jogar um PDF de 100 páginas inteiro de uma vez?"))