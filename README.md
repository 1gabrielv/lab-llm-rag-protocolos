# Laboratório de LLM e RAG para Consulta de Protocolos Hospitalares

Repositório de estudos práticos e prototipação experimental em Python utilizando a SDK oficial do Google Gemini (`google-genai`). O projeto reúne testes incrementais desenvolvidos para validar os fundamentos técnicos de **Large Language Models (LLMs)**, **Embeddings** e **Retrieval-Augmented Generation (RAG)** aplicados ao apoio à consulta de protocolos hospitalares (proposta de TCC 1 — Bacharelado em Sistemas de Informação, UFF).

## Objetivos Técnicos

* Explorar chamadas à API do Gemini (`gemini-3.5-flash-lite`) com controle de `system_instruction`, `temperature`, histórico de conversação e monitoramento de tokens (`usage_metadata`).
* Implementar estratégias de pré-processamento textual, fatiamento em blocos (`chunking`) com sobreposição (`overlap`) e geração de vetores semânticos (`gemini-embedding-001`).
* Validar mecanismos de busca vetorial por similaridade do cosseno com filtro por limiar mínimo de relevância para mitigar alucinações em consultas baseadas em documentos.

## Estrutura do Projeto

* `01_fundamentos_llm/`: Testes isolados de geração de texto, contagem de tokens, roteamento de tarefas (resumo, classificação, extração estruturada) e manutenção de histórico de conversa.
* `02_chunking_embeddings/`: Experimentos de limpeza de texto, divisão em *chunks* com *overlap*, geração de *embeddings* e ranqueamento por similaridade do cosseno.
* `03_prototipo_rag/`: Integração entre recuperação semântica de trechos relevantes e geração condicionada ao contexto recuperado.

## Tecnologias Utilizadas

* Python 3.11+
* Google GenAI SDK (`google-genai`) — modelos `gemini-3.5-flash-lite` e `gemini-embedding-001`
* `python-dotenv` — gerenciamento local de variáveis de ambiente

## Como Executar

1. Clone o repositório e acesse a pasta do projeto:

```bash
git clone https://github.com/1gabrielv/lab-llm-rag-protocolos.git
cd lab-llm-rag-protocolos
```

2. Crie e ative um ambiente virtual e instale as dependências:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install google-genai python-dotenv
```

3. Crie um arquivo `.env` na raiz do projeto com a sua chave de API:

```env
GEMINI_API_KEY="sua_chave_aqui"
```

4. Execute qualquer script do laboratório:

```bash
python 03_prototipo_rag/seu_arquivo.py
```

## Limitações Atuais e Próximos Passos

* Armazenamento em memória: os vetores são gerados e mantidos em memória durante a execução; os próximos passos incluem persistência local ou banco vetorial.
* Base de dados sintética: os testes atuais utilizam trechos curtos e simulados de protocolos para validação arquitetural, sem dados clínicos reais.
* Avaliação de recuperação: calibração de tamanho de *chunk*, *overlap* e limiares de similaridade para diferentes estruturas de documentos.
