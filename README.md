# AI Codebase Intelligence

AI Codebase Intelligence is a backend AI system for indexing, searching, and understanding software repositories.

It combines lexical retrieval, semantic search, reranking, RAG, background processing, caching, and MCP tools so developers can ask questions about a codebase and get answers grounded in the actual source files.

**v0.2 adds two upgrades on top of the vector pipeline:**

- **Vectorless RAG**: an AST-based tree of the repository (folders → files → classes → functions) that retrieval *navigates*, with no embeddings or vector database involved.
- **Agentic RAG**: an LLM agent that decides, step by step, whether to use vector search, vectorless tree search, exact symbol lookup or file reading, and loops until it has enough evidence for multi-file questions.

Both retrieval styles work together: their results are fused with RRF and reranked, and a router sends simple questions down the original fast path. See [v0.2 Upgrade: Vectorless + Agentic RAG](#v02-upgrade-vectorless--agentic-rag).

## Why it exists

Understanding an unfamiliar repository usually means manually searching files, following imports, and tracing how different parts of the system connect.

This project reduces that work by indexing the repository once and making the code searchable through natural-language questions.

Instead of sending an entire repository to an LLM, the system retrieves only the most relevant code and gives that context to the model.

## Key Features

- BM25 lexical search
- Semantic search with embeddings
- Pinecone vector storage
- Reciprocal Rank Fusion
- Cross-encoder reranking
- RAG answers grounded in source code
- File and line-range citations
- JWT authentication
- PostgreSQL persistence
- Redis caching
- Celery background indexing
- MCP tools for AI clients
- Retrieval evaluation with Hit@5 and MRR@5
- Docker Compose environment
- **New in v0.2:** vectorless tree retrieval (no embeddings)
- **New in v0.2:** vector + vectorless fusion (RRF across retriever types)
- **New in v0.2:** agentic RAG built with LangGraph, with 5 read-only tools and guardrails
- **New in v0.2:** query router (fast path vs agent)
- **New in v0.2:** agent runs as a Celery job; agent trace returned for explainability

## How It Works

```text
Repository
    |
    v
Ingestion
    |
    v
Chunking + Structured Metadata (AST)
    |
    +-----------------------+---------------------------+
    |                       |                           |
    v                       v                           v
BM25 Search          Semantic Embeddings        Tree Index (v0.2)
                            |                 folders > files > classes
                            v                 > functions + summaries
                         Pinecone                       |
    |                       |                           |
    +-----------+-----------+                           |
                |                                       |
          VECTOR SIDE                            VECTORLESS SIDE
                |                                       |
                +-------------------+-------------------+
                                    |
                                    v
              Router: simple question?  ---- yes ---->  Fast RAG
                                    |                 (RRF + rerank + 1 LLM call)
                                    no
                                    v
                         LangGraph agent (v0.2)
           search_code | tree_search | find_symbol | read_code | list_dir
                                    |
                                    v
                        Evidence -> Ollama answer
                                    |
                                    v
               Grounded Answer + Citations (citation check)
```

Repository indexing runs asynchronously:

```text
FastAPI
   |
   v
 Redis
   |
   v
Celery Worker
   |
   +--> Ingestion
   +--> Chunking
   +--> Metadata Extraction
   +--> Tree Indexing (vectorless, v0.2)
   +--> Embedding / Pinecone Indexing
```

Redis is also used to cache repeated RAG responses.

## Demo

AI Codebase Intelligence indexes a repository and lets you ask questions about the code using a grounded RAG pipeline.

![AI Codebase Intelligence RAG demo](docs/demo.png)

### What the demo shows

The demo runs the full pipeline:

`FastAPI → PostgreSQL → Redis → Celery → Ingestion → Chunking → Embeddings → Pinecone → BM25 + Semantic Search → RRF → Cross-Encoder Reranking → Ollama RAG → Source Citations → Redis Cache`

The example asks:

> **How does authentication work in this application?**

The system retrieves the relevant implementation, generates an answer using the retrieved code, and returns source citations such as `app/api/auth.py`, `app/services/auth.py`, `app/api/dependencies.py`, and `app/core/security.py`.

The same question is then submitted again to demonstrate Redis caching, returning `cache_hit: true`.

### Video Demo

[Watch the full terminal demo](docs/demo.mp4)

## Retrieval Pipeline

The project uses multiple retrieval strategies rather than relying only on vector search.

### BM25

BM25 is used for lexical retrieval.

It performs well when queries contain exact identifiers, function names, variable names, or terminology used directly in the code.

Example:

```text
decode_access_token
```

### Semantic Search

Code chunks are converted into embeddings and indexed in Pinecone.

A natural-language question is embedded using the same model and compared against the indexed vectors.

This allows the system to find relevant code even if the user's wording is different from the implementation.

Example:

```text
Where does the application check whether a user is logged in?
```

### Reciprocal Rank Fusion

BM25 and semantic search return different score types, so their raw scores are not directly comparable.

RRF combines the two ranked lists using result positions instead.

### Cross-Encoder Reranking

The fused candidates are passed through a cross-encoder reranker.

The reranker evaluates the query and code candidate together and produces the final result ordering.

The best-ranked chunks are then passed to the LLM.

## Retrieval Evaluation

I created a small ground-truth evaluation set and compared the retrieval approaches using Hit@5 and MRR@5.

| Retrieval Method | Hit@5 | MRR@5 |
| --- | ---: | ---: |
| BM25 | 0.750 | 0.500 |
| Semantic | 1.000 | 0.854 |
| Hybrid RRF | 0.875 | 0.692 |
| RRF + Reranker | **1.000** | **0.875** |

The evaluation showed that adding more retrieval components did not automatically improve retrieval.

Equal-weight RRF performed worse than semantic search by itself.

After adding cross-encoder reranking, the final pipeline maintained a Hit@5 of `1.000` and improved MRR@5 from `0.854` to `0.875`.

This is why the final RAG pipeline uses reranked retrieval.

## v0.2 Upgrade: Vectorless + Agentic RAG

### Why upgrade

The original pipeline retrieves **once**: top 80-line chunks, reranked, sent to the LLM. Two weaknesses showed up:

1. **Chunk boundaries.** Fixed 80-line windows can split a function, or return a similar-looking but wrong file.
2. **Multi-hop questions.** "How does login work end to end?" needs code from several files (route → service → password check → token creation). One retrieval pass often finds only part of the chain.

v0.2 adds a **vectorless retriever** for the first problem and an **agent** for the second, while keeping the original pipeline as the fast path.

### Vectorless retrieval (tree navigation)

During indexing, a new Celery stage builds a tree in the `code_nodes` table from the files and the Python AST:

```text
repository
 └─ app/            contains: __init__.py, api/, core/, main.py, mcp/, models/, ...
     └─ core/       contains: __init__.py, celery_app.py, config.py, database.py, security.py
         └─ security.py
              defines: hash_password, verify_password, create_access_token,
              decode_access_token. imports: datetime, jose, passlib.context, app.core.config
             ├─ hash_password        def hash_password(password). calls: hash
             ├─ verify_password      def verify_password(password, password_hash). calls: verify
             ├─ create_access_token  def create_access_token(user_id). calls: encode, now, timedelta, str
             └─ decode_access_token  def decode_access_token(token). calls: decode, get, int
```

(These are the real summaries generated for this repository.)

Every node has a short **structural summary** built from the AST: signature, docstring, called functions, imports. No LLM is needed at indexing time. Set `TREE_SUMMARY_MODE=llm` to also add LLM-written file summaries; if Ollama is unavailable this falls back to the structural summary.

At query time the search **walks the tree from the root** with beam search (`TREE_BEAM_WIDTH=3`), the way a developer opens `app/` → `core/` → `security.py` → `decode_access_token`:

- **Lexical navigation (default):** children are scored with identifier-aware terms (`decode_access_token` → `decode`, `access`, `token`), IDF-weighted, using the node's own text plus everything below it. Abbreviations match by prefix (`auth` ↔ `authentication`).
- **LLM navigation (`TREE_NAVIGATION_MODE=llm`):** at each level the local LLM picks the branches to open, using Ollama JSON mode. It falls back to lexical scoring on any failure.

Results return **whole functions/classes with exact line ranges** plus the **trail** that led there, e.g. `app > app/core > app/core/security.py > app/core/security.py::decode_access_token`.

### Vector + vectorless fusion

`/search/fused` runs both sides and merges them with Reciprocal Rank Fusion. Chunks and functions have no shared ID, so results are matched by **same file + overlapping line range**. Code found by both sides gets the highest score, and the narrowest range is kept: a precise function beats an 80-line chunk. The cross-encoder then reranks the fused list.

If the vector side is down (Pinecone or embeddings unavailable), fused search **degrades to BM25 + vectorless** instead of failing.

### Agentic RAG

The agent turns the fixed pipeline into a loop, built as a **LangGraph** `StateGraph` in `app/services/agent/agent.py`:

```text
START -> decide -> run_tool --+
           ^                  |
           +-- not done yet --+
                              | done
                              v
        evidence found? -- no --> fallback (fused search)
                | yes                |
                v                    v
              write_answer  <--------+
                v
               END
```

| Node | Job |
| --- | --- |
| `decide` | the LLM picks one tool, or finishes |
| `run_tool` | runs the tool and keeps new evidence |
| `fallback` | uses fused search if no evidence was found |
| `write_answer` | writes the answer with citations |

The nodes share one typed state: the question, tool history, evidence, token counts and stop reason. In the `decide` node, the LLM returns one JSON tool call:

| Tool | Backed by | Best for |
| --- | --- | --- |
| `search_code` | BM25 + Pinecone hybrid, reranked | behaviour/concepts |
| `tree_search` | vectorless tree navigation | "where is X handled?" |
| `find_symbol` | AST symbol table | exact names like `verify_password` |
| `read_code` | exact lines from `code_files` | following a call into another file |
| `list_dir` | indexed file paths | exploring structure |
| `finish` | - | enough evidence collected |

Example for *"How does login work end to end?"*. The tool results below are real outputs on this repository's code; the sequence of calls is the path the agent is designed to take:

```text
1. find_symbol("login")                -> app/api/auth.py:49-68           (route)
                                          app/services/auth.py:38-58      (AuthService.login)
2. find_symbol("verify_password")      -> app/core/security.py:19-26      (bcrypt check)
3. find_symbol("create_access_token")  -> app/core/security.py:29-45      (JWT creation)
4. finish
-> answer written only from those 4 pieces of evidence, with [1]-[4] citations
```

A single top-5 chunk retrieval can return only part of this chain. The agent follows `AuthService.login`'s calls into `security.py`.

Guardrails, designed for a small local model (`qwen2.5-coder:3b`):

- **Step limit** (`AGENT_MAX_STEPS=5`) and **evidence cap** (`AGENT_MAX_EVIDENCE=8`).
- **Strict JSON tool calls** (Ollama JSON mode); unknown tools are rejected.
- **Duplicate-call detection**: the agent is told to try something else.
- **Parse-failure budget**: after 2 invalid outputs it stops and **falls back to fused search**, so a question never ends with no context.
- **Separate calls for gathering and answering.** A 3B model is more reliable doing one job per prompt.
- **Citation check**: every `[n]` in the answer must point to collected evidence; invalid ones are reported in `invalid_citations`.
- **All tools are read-only** and scoped to the user's repository.

### Router

`mode="auto"` sends each question to the fast path or the agent using cheap rules, with no LLM call. Multi-hop cues ("end to end", "flow", "trace", "what happens when", "why", several identifiers) go to the agent; single lookups stay on the fast path. The response includes `route_reason`.

### New API

| Endpoint | Purpose |
| --- | --- |
| `POST /tree-index/build` | build/rebuild the vectorless tree (also runs inside the indexing job) |
| `POST /search/vectorless` | tree-navigation search, returns trails |
| `POST /search/fused` | vector + vectorless, RRF, reranked |
| `POST /rag/ask` | now takes `"mode": "fast" \| "agentic" \| "auto"` (default `fast`, the original behaviour) |
| `POST /rag/ask/agentic-job` | runs the agent in Celery; poll `GET /jobs/{job_id}` |

```json
POST /rag/ask
{
  "repository_id": 1,
  "query": "How does login work end to end?",
  "mode": "auto"
}
```

The agentic response adds `steps`, `stop_reason`, `used_fallback`, `invalid_citations` and a `trace` of every tool call.

New MCP tools: `tree_search` and `ask_codebase_agentic`.

### v0.2 evaluation

Vectorless retrieval needs no vector database, so it can be evaluated fully offline. `evaluation/evaluate_offline.py` indexes the code into SQLite and scores the same 8 benchmark questions:

| Retrieval method (offline, original v0.1 code) | Hit@5 | MRR@5 |
| --- | ---: | ---: |
| BM25 | 0.750 | 0.473 |
| **Vectorless tree navigation** | 0.875 | **0.812** |
| **BM25 + vectorless (RRF)** | **1.000** | 0.781 |

- Vectorless alone ranks the right file higher than BM25 (MRR 0.812 vs 0.473), and returns the exact function rather than an 80-line chunk.
- Fusing BM25 with vectorless found a relevant file for **every** question (Hit@5 1.000) **without any embeddings**.
- The BM25 number here (0.473) is close to the original README's 0.500, which suggests the offline setup is comparable.

Honest limits:

- 8 questions is a **small benchmark**. Treat these as directional, not conclusive.
- Prefix matching for abbreviations was added after a first run (it improved vectorless MRR from 0.625 to 0.812). It is a general code-search rule, but it was chosen while looking at this benchmark.
- The full `fused` method (vector + vectorless + reranker) and the agent's **answer quality** need the full stack (Pinecone + Ollama) and have **not been benchmarked yet**. Run `python -m evaluation.evaluate_retrieval --methods reranked vectorless fused` to measure them.

## RAG Flow

```text
Question
   |
   v
BM25 + Semantic Retrieval
   |
   v
RRF Candidate Fusion
   |
   v
Cross-Encoder Reranking
   |
   v
Top Code Chunks
   |
   v
Prompt Construction
   |
   v
Local LLM
   |
   v
Answer + Source Metadata
```

The model is instructed to answer only from the retrieved context and avoid inventing files, functions, classes, or behavior.

A response includes the source files and line ranges used during retrieval.

## Example

Input:

```text
How does authentication work in this application?
```

The system can retrieve code from files such as:

```text
app/api/dependencies.py
app/core/security.py
app/api/auth.py
app/services/auth.py
```

The LLM then receives only those relevant chunks and generates a grounded explanation of the authentication flow.

The response also includes metadata such as:

```text
path: app/core/security.py
start_line: 1
end_line: 57
```

## Background Processing

Repository indexing can take longer than a normal API request because it involves:

- reading repository files
- chunking source code
- extracting structured metadata
- building the vectorless tree index
- generating embeddings
- indexing vectors in Pinecone

These operations are processed asynchronously using Celery.

The API creates a background task and immediately returns a job ID.

Redis acts as the Celery broker and result backend.

The worker then performs:

```text
Ingestion
   |
   v
Chunking
   |
   v
Metadata Extraction
   |
   v
Tree Indexing (vectorless)
   |
   v
Embedding Generation
   |
   v
Pinecone Indexing
```

Clients can query the job status endpoint to monitor progress.

## Caching

Redis is also used to cache RAG responses.

The cache key is generated from:

```text
repository
query
top_k
```

The first request runs the full retrieval and generation pipeline:

```text
Question
   |
   v
Cache Miss
   |
   v
Retrieval
   |
   v
Reranking
   |
   v
LLM
   |
   v
Store Result
```

An identical request can return directly from Redis:

```text
Question
   |
   v
Cache Hit
   |
   v
Cached Response
```

## MCP

The project includes a Model Context Protocol server.

It exposes read-only tools that allow compatible AI clients to interact with indexed repositories.

Available tools:

```text
search_code
get_file
list_symbols
ask_codebase
tree_search            (v0.2)
ask_codebase_agentic   (v0.2)
```

### search_code

Search an indexed repository using the retrieval pipeline.

### get_file

Retrieve an indexed source file.

### list_symbols

Inspect structured symbols extracted from the repository.

### ask_codebase

Ask a grounded RAG question about a repository.

### tree_search

Vectorless search: navigate folders → files → functions and return exact code with the navigation trail.

### ask_codebase_agentic

Ask a multi-hop question; the agent searches with vector and vectorless tools before answering.

The MCP interface is intentionally read-only.

It does not expose arbitrary shell execution or unrestricted file modification.

## Tech Stack

### Backend

- Python
- FastAPI
- SQLAlchemy
- PostgreSQL
- Pydantic
- Alembic

### AI and Retrieval

- Sentence Transformers
- Pinecone
- BM25
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Ollama (JSON mode for agent tool calls)
- Python `ast` tree index (vectorless retrieval)
- LangGraph (ReAct-style agent graph)

### Infrastructure

- Docker
- Docker Compose
- Redis
- Celery

### Integration

- Model Context Protocol

### Testing and Evaluation

- Pytest
- Hit@5
- MRR@5

## Quick Start

### Requirements

Install:

- Docker
- Docker Compose
- Ollama

You also need a Pinecone API key.

### 1. Clone the repository

```bash
git clone https://github.com/vedasai-17/AI-code-base-intelligence.git
cd AI-code-base-intelligence
```

### 2. Create `.env`

Use `.env.example` as the template.

Required configuration includes:

```env
DATABASE_URL=postgresql://postgres:postgres@db:5432/codebase_intelligence

PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=codebase-intelligence

OLLAMA_URL=http://host.docker.internal:11434
OLLAMA_MODEL=qwen2.5-coder:3b

REDIS_URL=redis://redis:6379/0
RAG_CACHE_TTL_SECONDS=900

JWT_SECRET_KEY=your_random_secret
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60

# v0.2 (all optional, defaults shown)
TREE_SUMMARY_MODE=structural      # structural | llm
TREE_NAVIGATION_MODE=lexical      # lexical | llm
TREE_BEAM_WIDTH=3
AGENT_MAX_STEPS=5
AGENT_MAX_EVIDENCE=8
AGENT_READ_MAX_LINES=120
LLM_TIMEOUT_SECONDS=120
```

Generate a JWT secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

Never commit `.env`.

### 3. Start Ollama

Pull the configured model:

```bash
ollama pull qwen2.5-coder:3b
```

Make sure Ollama is running.

### 4. Start the stack

```bash
docker compose up --build -d
```

Check the services:

```bash
docker compose ps
```

You should see:

```text
API
PostgreSQL
Redis
Celery Worker
```

### 5. Run migrations

```bash
docker compose exec api alembic upgrade head
```

### 6. Open Swagger

```text
http://localhost:8000/docs
```

From Swagger you can:

- register/login
- create repositories
- start indexing jobs
- run semantic search
- run BM25 search
- run hybrid search
- run reranked search
- build the vectorless tree index
- run vectorless and fused search
- ask RAG questions in `fast`, `agentic` or `auto` mode
- run the agent as a background job
- inspect job status

## Run Tests

```bash
docker compose exec api pytest -q
```

The unit tests cover the tree builder, vectorless navigation, cross-retriever fusion, the router, the agent loop and its guardrails. They use an in-memory SQLite database and scripted fake LLMs, so they run without Postgres, Pinecone or Ollama:

```bash
pip install -r requirements.txt
pytest -q
```

## Run Retrieval Evaluation

```bash
docker compose exec api python -m evaluation.evaluate_retrieval
```

Expected evaluation output for the current benchmark:

```text
bm25       Hit@5=0.750 MRR@5=0.500
semantic   Hit@5=1.000 MRR@5=0.854
hybrid     Hit@5=0.875 MRR@5=0.692
reranked   Hit@5=1.000 MRR@5=0.875
```

v0.2 methods (run the indexing job or `POST /tree-index/build` first):

```bash
docker compose exec api python -m evaluation.evaluate_retrieval --methods reranked vectorless fused
```

Offline evaluation of BM25 vs vectorless, with no Pinecone or Docker needed:

```bash
git archive <commit> | tar -x -C /tmp/code
python -m evaluation.evaluate_offline /tmp/code
```

## Terminal Demo

The strongest demo for this project is:

```text
Start repository indexing
        |
        v
Wait for Celery job
        |
        v
Ask a codebase question
        |
        v
Show grounded answer
        |
        v
Show source paths + line ranges
        |
        v
Repeat query
        |
        v
Show Redis cache hit
```

A good question to demonstrate is:

```text
How does authentication work in this application?
```

This shows the full project rather than only one component:

```text
FastAPI
Redis
Celery
PostgreSQL
BM25
Semantic Search
Pinecone
RRF
Reranker
Ollama
RAG
Caching
```

## Recording the Demo

Use OBS Studio or ScreenToGif.

Before recording:

1. Start Ollama.
2. Start Docker Compose.
3. Make sure the repository has already built at least once.
4. Open PowerShell in the repository root.
5. Increase the terminal font size so output is readable.

Record only the important workflow.

Avoid recording long model downloads or Docker builds.

A good final video should be around 30–60 seconds.

Show:

```text
background indexing job
question
grounded answer
source files
line ranges
cache hit
```

You can place the GIF or video near the top of this README after recording it.

## Security

- Passwords are hashed before storage.
- JWT authentication protects private endpoints.
- JWT secrets are loaded from environment variables.
- Repository access is restricted to the owning user.
- `.env` is excluded from version control.
- MCP tools are read-only.
- The LLM is instructed to answer from retrieved code context.

## What I Learned

The main lesson from this project was that building a RAG system involves much more than connecting an embedding model to an LLM.

Retrieval quality had to be measured rather than assumed.

The first hybrid retrieval implementation was more complex than semantic retrieval but performed worse on the evaluation set.

Building an evaluation pipeline exposed that problem.

Adding cross-encoder reranking improved the final ranking and gave a measurable reason to use the more complex retrieval pipeline.

The project also required building the engineering around the AI components:

- authentication
- persistent storage
- background jobs
- caching
- vector infrastructure
- API design
- testing
- configuration
- MCP tool access

The final result is a system where the LLM is one component inside a larger backend AI architecture.

### v0.2 lessons

- **Structure is a retrieval signal.** Code already has a tree (folders, files, classes, functions). Navigating it beat chunk-level BM25 on ranking (MRR 0.812 vs 0.473) without any embeddings.
- **Different retrievers fail differently.** BM25 and tree navigation missed different questions, and fusing them covered all 8.
- **Small models need guardrails, not trust.** The agent uses JSON mode, a step limit, duplicate detection, a fallback path and a citation check, because a 3B model will sometimes loop or produce invalid output.
- **Not every question needs an agent.** The router keeps simple lookups on the single-call path and spends extra LLM calls only on multi-hop questions.

## Project history

- **v0.1:** the hybrid RAG pipeline (BM25 + semantic search, RRF, cross-encoder reranking), background indexing with Celery, Redis caching, JWT authentication and the MCP server.
- **v0.2:** vectorless retrieval, vector + vectorless fusion, agentic RAG, the query router and offline evaluation.
- **Later:** the agent loop was moved from plain Python to LangGraph, with the same behaviour.