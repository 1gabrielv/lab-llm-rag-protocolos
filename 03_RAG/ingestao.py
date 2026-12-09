from datetime import date
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()


def limpar_texto(texto: str) -> str:
    return " ".join(texto.split())

def quebrar_em_chunks(texto: str, tamanho: int = 300, overlap: int = 50):
    texto_limpo = limpar_texto(texto)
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


def indexar_protocolos(
        pasta_protocolos: str = "03_RAG/protocolos",
        arquivo_saida: str = "base_protocolos.json",
        versao: str = "v1.0"
        ) -> None:

    pasta = Path(pasta_protocolos)
    if not pasta.exists():
        raise FileNotFoundError(f"Pasta '{pasta_protocolos}' não encontrada.")

    arquivos = sorted(list(pasta.glob("*.txt")) + list(pasta.glob("*.md")))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo .txt ou .md encontrado em '{pasta_protocolos}'.")

    base_indexada = []

    for caminho in arquivos:
        conteudo = caminho.read_text(encoding="utf-8")
        chunks = quebrar_em_chunks(conteudo, tamanho=300, overlap=50)

        for idx, chunk in enumerate(chunks):
            registro = {
                "caminho": f"{caminho.stem}_c{idx}",
                "metadados": {
                    "protocolo": caminho.stem,
                    "arquivo": caminho.name,
                    "versao": versao,
                    "data_indexacao": date.today().isoformat() 
                },
                "texto": chunk,
                "vetor": gerar_embedding(chunk)
            }
            base_indexada.append(registro)

        Path(arquivo_saida).write_text(
            json.dumps(base_indexada, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print(f"Indexação concluída: {len(base_indexada)} chunks salvos em '{arquivo_saida}'.")


if __name__ == "__main__":
    indexar_protocolos()    