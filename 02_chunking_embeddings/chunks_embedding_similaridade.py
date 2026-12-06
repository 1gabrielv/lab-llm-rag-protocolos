import math
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

def quebrar_em_chunks(texto: str, tamanho: int = 220, overlap: int = 40) -> list[str]:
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


def gerar_embedding(texto: str) -> list[str]:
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


protocolo_exemplo = """
Protocolo de Triagem e Observação 08:
Pacientes admitidos com dor torácica aguda devem passar por avaliação inicial imediata e registro de sinais vitais a cada 15 minutos na primeira hora.
Caso haja queda abrupta da pressão arterial ou alteração do nível de consciência, acionar imediatamente a equipe médica de plantão e registrar no prontuário.
Para pacientes em pós-operatório de baixo risco na enfermaria, a aferição de temperatura, frequência cardíaca e pressão ocorre a cada 4 horas, salvo orientação médica distinta.
A liberação para alta da observação exige reavaliação clínica documentada e estabilidade hemodinâmica nas últimas 2 horas.
"""

chunks = quebrar_em_chunks(protocolo_exemplo, tamanho=220, overlap=40)
base_vetorial = []

for i, chunk in enumerate(chunks):
    vetor = gerar_embedding(chunk)
    base_vetorial.append({
        "id": i,
        "texto": chunk,
        "vetor": vetor       
    })


perguntas_teste = [
    "Com que frequência medem os sinais vitais em quem tem dor torácica no início?",
    "Quando um paciente pode receber alta da observação?",
    "Qual a temperatura mais fria do universo?"
]

for pergunta in perguntas_teste:
    vetor_pergunta = gerar_embedding(pergunta)
    ranqueados = sorted(
        base_vetorial,
        key=lambda item: similaridade_cosseno(vetor_pergunta, item["vetor"]),
        reverse=True
    )
    print(f"\nPERGUNTA: {pergunta}")
    for item in ranqueados[:2]:
        score = similaridade_cosseno(vetor_pergunta, item["vetor"])
        print(f"  [Score: {score:.4f}] Chunk {item['id']}: {item['texto']}")
