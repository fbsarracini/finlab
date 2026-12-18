# finlab

> [🇺🇸 English](README.md) · 🇧🇷 Português

Projeto prático de estudo de **Retrieval-Augmented Generation (RAG)** aplicado a documentos financeiros. O finlab baixa relatórios da SEC (10-K e 10-Q) do EDGAR, divide o texto em chunks semânticos, indexa tudo no Qdrant com três tipos de embedding e expõe uma API de busca híbrida com re-ranking por late interaction.

O objetivo é aprender construindo. Cada etapa do pipeline é pequena e fácil de trocar, para testar estratégias de chunking, embedding, fusão e re-ranking com texto financeiro real, denso e ruidoso.

---

## Por que relatórios financeiros?

Os filings da SEC são um bom laboratório de RAG:

- **Documentos longos e estruturados.** São divididos em *Items* numerados (1A Risk Factors, 7 MD&A, 8 Financial Statements…), então a recuperação precisa levar em conta a seção.
- **Vocabulário de domínio.** Termos como *EBITDA*, *goodwill impairment* e *foreign currency hedging* pedem busca lexical (esparsa), além da semântica (densa).
- **Boilerplate repetido.** Linguagem jurídica que se repete entre seções e filings dificulta um ranking preciso.
- **Perguntas reais com resposta verificável.** "Quais os principais riscos de supply chain da Apple?" pode ser conferida no texto original.
- **Gratuito e público.** A API do EDGAR não exige acesso pago.

## Objetivos de estudo

| # | Objetivo | Onde está |
|---|----------|-----------|
| 1 | **Aquisição de dados:** buscar e parsear documentos reais de uma fonte pública | `ingestion/utils/edgar_client.py` |
| 2 | **Chunking semântico:** ir além do corte por tamanho fixo, agrupando parágrafos por significado (HDBSCAN) dentro de um limite de tokens | `ingestion/utils/semantic_chunker.py` |
| 3 | **Indexação multi-vetor:** guardar vetores densos, esparsos (BM25) e multi-vetores ColBERT para o mesmo chunk | `ingestion/create_collection.py`, `ingestion/ingestion.py` |
| 4 | **Recuperação híbrida:** combinar resultados densos e esparsos com Reciprocal Rank Fusion (RRF) | `api/services/search.py` |
| 5 | **Re-ranking:** reordenar os candidatos fundidos com late interaction do ColBERT (MaxSim) | `api/services/search.py` |
| 6 | **Serving:** expor a recuperação como API REST tipada | `api/` (FastAPI + Pydantic) |
| 7 | **Geração** *(próximo)*: passar o contexto recuperado para um LLM e responder com citações | planejado |
| 8 | **Avaliação** *(próximo)*: medir a qualidade da recuperação e das respostas | planejado |

## Arquitetura

```
                 ┌──────────────────────── INGESTÃO (offline) ─────────────────────────┐
                 │                                                                     │
  SEC EDGAR ──▶ EdgarClient ──▶ SemanticChunker ──▶ fastembed ──▶ Qdrant "financial"   │
  (10-K/10-Q)    items 1,1A,7…   MiniLM + HDBSCAN    • dense  (MiniLM, 384d)            │
                 + metadados     ≤ 300 tokens        • sparse (BM25)                    │
                                                     • colbert (ColBERTv2, 128d × N)    │
                 └─────────────────────────────────────────────────────────────────────┘

                 ┌──────────────────────────── CONSULTA (online) ──────────────────────┐
                 │                                                                     │
  POST /search ─▶ embed da query (dense + sparse + colbert)                            │
                 │                                                                     │
                 ├─▶ prefetch dense  top-20 ─┐                                         │
                 ├─▶ prefetch sparse top-20 ─┴─▶ fusão RRF top-15 ─▶ ColBERT MaxSim    │
                 │                                                   rerank top-k      │
                 └─▶ scores normalizados + texto + metadados ◀────────────────────────┘
```

### Pipeline de recuperação em detalhe

1. **Busca densa** (`all-MiniLM-L6-v2`, cosseno) encontra trechos semanticamente parecidos, inclusive paráfrases.
2. **Busca esparsa** (`Qdrant/bm25`) encontra correspondências exatas de palavras-chave, como tickers, termos contábeis e números.
3. **Fusão RRF** junta as duas listas pela posição no ranking, e não pelo score bruto, então não é preciso calibrar escalas diferentes.
4. **Re-ranking ColBERT** compara cada embedding de token da query com cada embedding de token do documento (MaxSim). É mais preciso que um vetor único e mais barato que um cross-encoder. Roda só nos candidatos da fusão.
5. **Normalização** divide cada score pelo maior score, deixando os resultados numa escala de 0 a 1 relativa ao melhor resultado.

As três etapas rodam em **uma única chamada `query_points`** do Qdrant, usando `prefetch` aninhado.

### Chunking semântico em detalhe

O `SemanticChunker` faz mais que cortar a cada N tokens:

1. Descarta linhas curtas (≤ 10 palavras), o que remove cabeçalhos, resíduos de página e fragmentos de tabela.
2. Gera o embedding de cada parágrafo com MiniLM.
3. Agrupa os parágrafos com **HDBSCAN**. Parágrafos do mesmo tema ficam juntos mesmo quando estão longe um do outro no documento.
4. Empacota cada cluster em chunks de no máximo `max_tokens` tokens (300 por padrão).
5. Parágrafos que o HDBSCAN não consegue agrupar (ruído) são reagrupados com um tamanho mínimo de cluster menor. Os que ainda sobram viram chunks de um parágrafo só.

> **Nota de estudo:** o clustering agrupa parágrafos pelo significado, não pela posição. Um chunk pode misturar parágrafos de partes diferentes do filing, o que ajuda o recall por tema mas pode perder contexto local. Comparar com chunking sequencial ou por janela deslizante é um bom experimento.

## Stack

| Camada | Ferramentas |
|--------|-------------|
| Fonte de dados | [edgartools](https://github.com/dgunning/edgartools) (SEC EDGAR) |
| Chunking | sentence-transformers, HDBSCAN, tokenizers HF |
| Embeddings | [fastembed](https://github.com/qdrant/fastembed): MiniLM (denso), BM25 (esparso), ColBERTv2 (late interaction) |
| Banco vetorial | [Qdrant](https://qdrant.tech/) (named vectors, sparse vectors, multivector, prefetch aninhado) |
| API | FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| Ferramental | Python 3.12, [uv](https://github.com/astral-sh/uv) |

## Estrutura do projeto

```
finlab/
├── ingestion/
│   ├── create_collection.py   # cria a collection no Qdrant (dense + sparse + colbert)
│   ├── ingestion.py           # EDGAR → chunks → embeddings → Qdrant
│   ├── test-query.py          # script avulso de consulta híbrida
│   └── utils/
│       ├── edgar_client.py    # busca o filing mais recente e extrai os Items escolhidos
│       └── semantic_chunker.py
└── api/
    ├── main.py                # app FastAPI: GET /, POST /search
    ├── config/settings.py     # configuração via variáveis de ambiente
    ├── models/search.py       # schemas de request/response
    └── services/
        ├── embeddings.py      # embedding da query (3 modelos)
        └── search.py          # busca híbrida + rerank
```

## Como rodar

### 1. Pré-requisitos

- Python 3.12+ e `uv`
- Uma instância do Qdrant: Qdrant Cloud, ou local com `docker run -p 6333:6333 qdrant/qdrant`
- Um e-mail para o `User-Agent` do EDGAR. A SEC exige.

### 2. Instalação

```bash
uv sync
# dependências usadas só na ingestão (ainda não declaradas no pyproject.toml):
uv add edgartools hdbscan sentence-transformers transformers
```

### 3. Configuração

Crie um `.env` **tanto** em `api/` **quanto** em `ingestion/`, ou crie um symlink de um para o outro. Os scripts de ingestão chamam `load_dotenv()`, e a API lê o `.env` do diretório onde é executada.

```dotenv
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
EDGAR_IDENTITY_EMAIL=voce@exemplo.com
# para a etapa de geração (em breve)
OPENAI_API_KEY=
GROQ_API_KEY=
```

### 4. Ingestão

```bash
cd ingestion
uv run python create_collection.py   # só uma vez
uv run python ingestion.py           # 10-K + 10-Q mais recentes da AAPL
uv run python test-query.py          # teste rápido
```

### 5. Subir a API

```bash
cd api
uv run uvicorn main:app --reload
```

```bash
curl -X POST localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "what are the main financial risks?", "limit": 3}'
```

A documentação interativa fica em `http://localhost:8000/docs`.
