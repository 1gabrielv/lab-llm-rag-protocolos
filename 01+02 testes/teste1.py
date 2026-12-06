from google import genai
from google.genai import types
from dotenv import load_dotenv
import math

load_dotenv()

client = genai.Client()

historico: list[types.Content] = []

def conversar(mensagem_user: str, base_vetorial: list[dict], limiar_minimo: float = 0.6) -> str:
    vetor_mensagem = gerar_embedding(mensagem_user)

    ranqueados = []
    for item in base_vetorial:
        score = similaridade_cosseno(vetor_mensagem, item["vetor"])
        ranqueados.append((score, item["id"], item["texto"]))

    ranqueados.sort(key=lambda tupla: tupla[0], reverse=True)
    melhores = ranqueados[:3]
    melhor_score = melhores[0][0] if melhores else 0.0

    if melhor_score >= limiar_minimo:
        trechos = "\n".join(
            f"[Chunk {chunk_id} | score={score:.4f}]: {texto_chunk}"
            for score, chunk_id, texto_chunk in melhores
            if score >= limiar_minimo 
        )

        mensagem_enviada = (
            f"Base relevante encontrada:\n{trechos}\n\n"
            f"Pergunta: {mensagem_user}"
        )

        instrucao = (
            "Você é um assistente técnico. Quando houver 'Base relevante encontrada', "
            "responda priorizando e respeitando estritamente os fatos desses trechos, "
            "sem inventar dados que não estejam ali. "
            "informando que a resposta atual provém da base de dados."
        )

    else:
        mensagem_enviada = (
            f"(Sem trecho forte na base documental para esta consulta; score máximo={melhor_score:.4f})\n"
            f"Mensagem: {mensagem_user}"
        )

        instrucao = (
            "Você é um assistente útil e direto. Não há trecho relevante da base documental "
            "para esta mensagem: responda normalmente como assistente geral em conversas "
            "cotidianas ou dúvidas fora da base, sem fingir que isso veio do protocolo, "
            "informando que a resposta atual não provém da base de dados."
        )


    historico.append(
        types.Content(
            role='user',
            parts=[types.Part.from_text(text=mensagem_enviada)]
        )
    )

    resposta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=historico, 
        config=types.GenerateContentConfig(
            system_instruction= instrucao,
            temperature=0.2
        )
    )

    texto_resposta = resposta.text or ""

    historico.append(
        types.Content(
            role='model',
            parts=[types.Part.from_text(text=texto_resposta)]
        )
    )

    return texto_resposta


def quebrar_em_chunks(texto: str, tamanho: int = 200, overlap: int = 40) -> list[str]:
    texto_limpo = " ".join(texto.split())
    chunks = []
    inicio = 0
    passo = max(1, tamanho - overlap)

    while inicio < len(texto_limpo):
        fim = inicio + tamanho
        pedaco = texto_limpo[inicio:fim].strip()
        if pedaco:
            chunks.append(pedaco)
        inicio += passo

    return chunks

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

def montar_base_vetorial(text: str) -> list[dict]:
    chunks = quebrar_em_chunks(text, tamanho=200, overlap=40)
    base = []

    for i, chunk in enumerate(chunks):
        base.append({
            "id": i,
            "texto": chunk,
            "vetor": gerar_embedding(chunk)
        })
    return base
        


if __name__ == "__main__":
    protocolo_exemplo = """
    Protocolo de Triagem 08: pacientes com dor torácica aguda devem ter sinais vitais
    registrados a cada 15 minutos na primeira hora. Queda abrupta de pressão ou alteração
    de consciência exigem acionamento imediato da equipe médica de plantão.
    Na enfermaria, pacientes em pós-operatório de baixo risco têm sinais vitais aferidos
    a cada 4 horas, salvo orientação médica diferente.
    """

    base_vetorial = montar_base_vetorial(protocolo_exemplo)
    print("Chat iniciado! Digite 'exit' para sair.\n")

    while True:
        pergunta = input("\nVocê: ").strip()

        if not pergunta:
            continue

        if pergunta.lower() == "exit":
            print("\nEncerrando o chat.")
            break

        resposta = conversar(pergunta, base_vetorial)
        print(f"\nIA:\n{resposta}\n{'-' * 50}")