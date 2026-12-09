import json
import math
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

def carregar_base(caminho_arquivo: str = "base_protocolos.json") -> list[dict]:
    caminho = Path(caminho_arquivo)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Base '{caminho_arquivo}' não encontrada. Execute 'ingestao.py' primeiro."
        )

    return json.loads(caminho.read_text(encoding="utf-8"))


def gerar_embedding(texto: str) -> list[float]:
    resultado = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texto
    )

    return resultado.embeddings[0].values


def similaridade_cosseno(v1: list[float], v2: list[float]) -> float:
    produto_escalar = sum(a * b for a, b in zip(v1, v2))
    norma1 = math.sqrt(sum(a * a for a in v1))
    norma2 = math.sqrt(sum(b * b for b in v2))
    if norma1 == 0 or norma2 == 0:
        return 0.0
    return produto_escalar / (norma1 * norma2)


def buscar_trechos_relevantes(
        pergunta: str,
        base: list[dict],
        limiar_minimo: float = 0.65,
        top_k: int = 3
) -> list[tuple[float, dict]]:
    vetor_pergunta = gerar_embedding(pergunta)
    ranqueados = []
    maior_score = 0.0 #-> opicional para testes

    for item in base:
        score = similaridade_cosseno(vetor_pergunta, item["vetor"])
        if score > maior_score: #-> opicional para testes
            maior_score = score #-> opicional para testes
        if score >= limiar_minimo:
            ranqueados.append((score, item))

    ranqueados.sort(key=lambda par: par[0], reverse=True)
        
    return ranqueados[:top_k], maior_score #-> retornar "maior score" é opicional para testes


def responder_consulta(
    pergunta: str,
    base: list[dict],
    historico: list[types.Content],
    limiar_minimo: float = 0.65
) -> str:
    trechos, maior_score = buscar_trechos_relevantes(pergunta, base, limiar_minimo, top_k = 3) #-> criar "maior score" é opicional para testes

    if trechos:
        contexto = "\n\n".join(
            f"[Fonte: {item['metadados']['protocolo']} ({item['metadados']['versao']}) | "
            f"Chunk: {item['caminho']} | score={score:.4f}]\n{item['texto']}"
            for score, item in trechos
        )

        mensagem_turno = (
            f"Trechos recuperados da base de protocolos:\n{contexto}\n\n"
            f"Pergunta: {pergunta}"
        )

        instrucao = (
            "Você é um assistente técnico de consulta a protocolos hospitalares. "
            "Responda priorizando e respeitando estritamente os fatos dos 'Trechos recuperados'. "
            "Cite explicitamente o nome do protocolo e o ID do chunk utilizado. "
            "Informe que a resposta provém da base de protocolos indexados e não invente condutas."
        )

    else:
        mensagem_turno = (
            f"(Sem trecho com similaridade >= {limiar_minimo:.2f} na base de protocolos, com score máximo de {maior_score}.)\n" #-> printar o valor de maior score é opicional para testes
            f"Mensagem: {pergunta}"
        )

        instrucao = (
            "Você é um assistente útil e direto. Não há trecho relevante na base de protocolos "
            "para esta mensagem: responda como assistente geral em conversas cotidianas ou "
            "dúvidas fora da base, informando claramente que a resposta não provém da base de protocolos."
        )


    mensagem_envio = list(historico)
    mensagem_envio.append(types.Content(
        role="user",
        parts=[types.Part.from_text(text=mensagem_turno)]
    ))

    resposta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=mensagem_envio,
        config=types.GenerateContentConfig(
            system_instruction=instrucao,
            temperature=0.2
        )
    )

    texto_resposta = resposta.text or ""

    historico.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=pergunta)]
        )
    )

    historico.append(
        types.Content(
            role="model",
            parts=[types.Part.from_text(text=texto_resposta)]
    ))

    return texto_resposta


if __name__ == "__main__":
    base_protocolos = carregar_base("base_protocolos.json")
    historico_conversa: list[types.Content] = []
    print("Assistente RAG iniciado. Digite 'exit' para sair.\n")

    while True:
        pergunta = input("\nVocê: ").strip()
        if not pergunta:
            continue
        if pergunta.lower() == "exit":
            print("\nEncerrando o chat.")
            break
        try:
            resposta = responder_consulta(pergunta, base_protocolos, historico_conversa)
            print(f"\nIA:\n{resposta}\n{'-' * 50}")
        except Exception as erro:
            print(f"\n[Aviso de erro na consulta]: {erro}\n{'-' * 50}")

