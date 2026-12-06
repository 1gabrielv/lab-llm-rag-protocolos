from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

historico: list[types.Content] = []

print("Chat iniciado! Digite 'exit' para sair.")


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
            system_instruction="Você é uma IA completa, como o GPT, Gemini, Claude"
            "que vai ter o trabalho de responder perguntas gerais e responder o usuário como as IAs de exemplo",
            temperature=0.1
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

while True:
    pergunta = input("Você: ")

    if not pergunta:
        continue

    if pergunta.strip().lower() == "exit":
        print("Obrigado! Até logo.")
        break


    print(conversar(pergunta))
