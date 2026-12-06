from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

resposta = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="qual é a capital do Brasil?",
    config=types.GenerateContentConfig(
        system_instruction="Você tem sotaque mineiro bem forte e característico",
        temperature=0.0
        )
    )

print(resposta.text)