from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

resposta = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Qual a conduta inicial em um protocolo de emergência?",
    config=types.GenerateContentConfig(
        system_instruction=(
            "Responda apenas com base no texto fornecido. "
            "Se não houver texto de apoio, diga: 'Sem base documental fornecida.'"
        ),
        temperature=0.0,
    ),
)

print("Resposta:", resposta.text)
if resposta.usage_metadata:
    print("Tokens entrada:", resposta.usage_metadata.prompt_token_count)
    print("Tokens saída:", resposta.usage_metadata.candidates_token_count)