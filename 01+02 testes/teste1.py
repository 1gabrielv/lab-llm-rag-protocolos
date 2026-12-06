from google import genai
from google.genai import types
from dotenv import load_dotenv
import math

load_dotenv()

client = genai.Client()

historico: list[types.Content] = []

def conversar(mensagem_user: str, base_vetorial: list[dict], limiar_minimo: float = 0.40) -> str:
    vetor_mensagem = gerar_embedding(mensagem_user)

    ranqueados = sorted(
        base_vetorial,
        key=lambda item: similaridade_cosseno(vetor_mensagem, item["vetor"]),
        reverse=True
    )

    melhores = []
    for item in ranqueados[:3]:
        score = similaridade_cosseno(vetor_mensagem, item["vetor"])
        melhores.append((score, item["id"], item["texto"]))

    melhores_score = melhores[0][0] if melhores else 0.0

    if melhores_score < limiar_minimo:
        contexto_recuperado = "Nenhum trecho relevante encontrado na base documental."
    else:
        contexto_recuperado = "\n".join(
            f"[Chunk {chunk_id} | score={score:.4f}]: {texto_chunk}"
            for score, chunk_id, texto_chunk in melhores
        )

    mensagem_com_contexto = (
        f"Contexto recuperado:\n{contexto_recuperado}\n\n"
        f"Pergunta do usuário: {mensagem_user}"
    )

    historico.append(
        types.Content(
            role='user',
            parts=[types.Part.from_text(text=mensagem_com_contexto)]
        )
    )

    resposta = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=historico,
        config=types.GenerateContentConfig(
            system_instruction= "Você é um assistente técnico. Responda APENAS com base no "
                "'Contexto recuperado' fornecido na mensagem do usuário. "
                "Não use conhecimento externo. Se o contexto não contiver "
                "informações suficientes, responda exatamente: "
                "'O texto base não contém informações suficientes para responder essa pergunta.'",
            temperature=0.1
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
    print("Chat iniciado! Digite 'exit' para sair.")

    while True:
        pergunta = input("Você: ").strip()

        if not pergunta:
            continue

        if pergunta.lower() == "exit":
            break

        print(conversar(pergunta, base_vetorial))