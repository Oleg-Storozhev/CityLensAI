# CityLens AI (v1.0.0)

[![CI](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml/badge.svg)](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml)

CityLens AI is an LLM-powered assistant for New York City urban analytics and public-service information. It combines stateful conversation, SQL-based analysis of real NYC 311 service requests, and Retrieval-Augmented Generation (RAG) over official NYC311 articles. The application uses FastAPI, Streamlit, LangGraph, PostgreSQL, Qdrant, multilingual E5 embeddings, and LangSmith.

**Version 1.0.0 — MVP:** four workflows are available in the application architecture: general chat, SQL analytics, document-based RAG, and combined SQL + RAG. The analytics dataset covers **January 2025**; procedural information comes from a separately collected document snapshot. This is a local-development MVP, not a production deployment.

## Features

- Stateful conversations with independent thread IDs and checkpointing.
- Streamlit chat interface and REST API with streaming responses.
- LLM-based intent classification and conditional workflow routing.
- Pydantic structured output for intent classification and SQL parameter extraction.
- Slot filling, parameter validation, and human-in-the-loop clarification.
- Workflow suspension and resumption using LangGraph interrupts.
- Parameterized, read-only SQL analytics over real NYC 311 data.
- Natural-language answer generation grounded in SQL results.
- Document collection and HTML preprocessing from the official NYC311 portal.
- Token-based recursive chunking, local multilingual E5 embeddings, and Qdrant vector indexing.
- Dense top-k retrieval with L2-normalized vectors and dot-product similarity.
- Document-grounded answers with numbered citations and source URLs.
- Combined SQL + RAG workflows that retrieve reporting procedures for categories identified by SQL.
- LangSmith tracing for graph execution and LLM calls.
- Local PostgreSQL infrastructure through Docker Compose and bulk CSV ingestion.

## LangGraph Architecture

CityLens AI uses LangGraph to orchestrate LLM workflows and manage application state.

- **State Management** — `ChatState` extends `MessagesState` with intent, SQL parameters, validation fields, query results, the combined request, and retrieved RAG chunks.
- **Message Reducers** — automatic merging of conversation messages using `add_messages`.
- **LLM Provider Factory** — supports Groq and Ollama. Groq inference has been tested locally; Ollama inference is not yet verified.
- **Structured Output** — converts natural-language requests into Pydantic models; intent classification uses strict JSON Schema for the configured Groq model.
- **Conditional Edges** — select the appropriate workflow and determine whether additional information is required.
- **Asynchronous Execution** — asynchronous graph, model, and database calls.
- **Checkpointing** — saves and restores graph state using `InMemorySaver`.

### Current Workflow

```mermaid
graph TD
    START([START]) --> intent[Intent Classifier]
    intent -->|general| general[General Chat]
    intent -->|sql| extract[SQL Parameter Extraction]
    intent -->|rag| retrieve[RAG Retrieve]
    intent -->|sql_rag| prepare[Preserve Combined Request]
    prepare --> extract
    extract --> validate[SQL Parameter Validation]
    validate -->|Missing or invalid parameters| ask[Interrupt / Ask User]
    ask -->|Resume with user response| extract
    validate -->|Valid parameters| execute[Execute Parameterized SQL]
    execute <-->|Read-only query / results| postgres[(PostgreSQL)]
    execute -->|sql| answer[SQL Answer Generation]
    execute -->|sql_rag| retrieve
    retrieve <-->|Vector query / chunks| qdrant[(Qdrant)]
    retrieve --> ragAnswer[RAG or Combined Answer]
    general --> END([END])
    answer --> END
    ragAnswer --> END
```

| Intent | Workflow |
|---|---|
| `general` | Conversation and general knowledge |
| `sql` | Counts, rankings, comparisons, and average resolution time |
| `rag` | Reporting procedures, public services, and official documentation |
| `sql_rag` | SQL analytics followed by document retrieval and a combined answer |

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `frontend/app.py` | Streamlit chat interface and HTTP response streaming |
| `api.py` | HTTP endpoints |
| `core/config.py` | Application, database, embedding, and retrieval configuration |
| `llm/chat.py` | Graph execution, streaming, interrupt detection, and resume |
| `llm/factory.py` | LLM provider initialization |
| `graph/graph.py` | Graph construction, conditional edges, and checkpointer configuration |
| `graph/nodes/general_chat.py` | General conversation |
| `graph/nodes/intent.py` | Structured intent classification |
| `graph/nodes/sql.py` | SQL parameter extraction, validation, execution, and answer generation |
| `graph/nodes/rag.py` | Retrieval, combined routing, context construction, and grounded answer generation |
| `embeddings.py` | Cached local E5 model, query/passage encoding, and L2 normalization |
| `state/chat.py` | Graph state definition |
| `state/sql.py` | SQL parameter and result types |
| `state/rag.py` | Retrieved chunk types and source metadata |
| `schemas/chat.py` | API request and response schemas |
| `sql/001_init.sql` | PostgreSQL table and index initialization |
| `scripts/ingest_311.py` | Bulk CSV ingestion into PostgreSQL |
| `scripts/collect_311_docs.py` | Official article discovery, HTML cleanup, and local JSON export |
| `scripts/index_311.py` | Token-based chunking, embedding generation, and Qdrant indexing |

Python package paths in the table are relative to `src/citylens/`; frontend, SQL, and ingestion files are relative to the repository root.

### Graph Visualization

To inspect the current graph structure:

```bash
uv run python -c "from citylens.graph.graph import graph; print(graph.get_graph().draw_mermaid())"
```

## SQL Analytics

### Dataset

CityLens AI uses the official [NYC 311 Service Requests dataset](https://data.cityofnewyork.us/d/erm2-nwe9), published through NYC Open Data.

The current dataset is restricted to requests created from January 1 through January 31, 2025, inclusive. It includes the following fields:

| Field | Description |
|---|---|
| `unique_key` | Unique service request identifier (primary key) |
| `created_date`, `closed_date` | Local NYC creation and closing timestamps |
| `complaint_type`, `descriptor` | Complaint category and additional description |
| `borough` | Borough associated with the request |
| `agency`, `status` | Responsible agency and request status |
| `incident_zip` | Incident ZIP code |
| `latitude`, `longitude` | Geographic coordinates, when available |

Data is stored in the `service_requests` PostgreSQL table, with indexes on creation date, borough, complaint type, and the combination of borough and complaint type.

### Supported Operations

| Operation | Description | Example |
|---|---|---|
| `count` | Count matching requests | How many service requests were reported in Manhattan? |
| `avg_resolution_hours` | Average time between creation and valid closing timestamps, in hours | What was the average resolution time for heating complaints? |
| `top` | Rank groups by request count | Show me the top 5 complaint types in Brooklyn. |

Supported grouping fields are `borough`, `complaint_type`, `agency`, and `status`. Requests can be filtered by borough, complaint category (case-insensitive substring matching), and date range.

### Parameter Extraction and Validation

For example, given the request:

> How many noise complaints were reported in Manhattan in January 2025?

An illustrative validated `SQLParameters` object is:

```json
{
  "aggregation": "count",
  "borough": "MANHATTAN",
  "complaint_type": "Noise",
  "group_by": null,
  "start_date": "2025-01-01",
  "end_date": "2025-01-31",
  "limit": null
}
```

The LLM extracts parameters; deterministic Python logic validates them before any database query is executed.

| Parameter | Validation / Default |
|---|---|
| `aggregation` | Required; one of the supported operations |
| `borough` | Optional; no borough filter if omitted |
| `complaint_type` | Optional; no category filter if omitted |
| `group_by` | Required for `top`; otherwise optional |
| `start_date`, `end_date` | Both must be provided if either is specified; otherwise the full month is used |
| `limit` | Optional; 1–100 when specified; defaults to 5 for `top` |

Date ranges must be ordered correctly and fall within January 2025. Grouped results are limited to at most 100 rows. Average resolution time excludes requests with missing closing timestamps or closing times earlier than their creation times.

### Human-in-the-loop: Interrupt and Resume

If required parameters are missing or invalid, the SQL workflow calls `interrupt()` instead of executing a query. LangGraph saves a checkpoint containing the intermediate state.

When the next message arrives with the same `thread_id`, the backend detects the pending interrupt and calls `Command(resume=message)`. The graph continues the SQL workflow without re-running intent classification.

Illustrative conversation:

| Speaker | Message |
|---|---|
| User | Show me the top 5 in Manhattan. |
| Assistant | What would you like to group the results by? |
| User | By complaint type. |
| Assistant | Returns the five most common matching complaint categories using PostgreSQL results. |

The workflow retains the existing borough and ranking parameters while collecting the missing grouping field. If the clarification is insufficient, another interrupt can be issued.

### Parameterized SQL and Answer Generation

The LLM does not generate executable SQL. Python constructs queries from validated parameters using `psycopg.sql` and binds user-provided values separately.

For the example above, the query is equivalent to:

```sql
SELECT NULL::text AS group_name, COUNT(*) AS value
FROM service_requests
WHERE created_date >= %s
  AND created_date < %s
  AND borough = %s
  AND STRPOS(LOWER(complaint_type), LOWER(%s)) > 0;
```

Bound values: `2025-01-01`, `2025-02-01`, `MANHATTAN`, and `Noise`. The exclusive upper bound includes the entirety of January 31. Dynamic grouping identifiers are restricted by the parameter schema and quoted with `sql.Identifier()`.

Queries execute asynchronously in a read-only transaction with a 10-second statement timeout. The SQL results are then supplied to the answer-generation model, which is instructed to explain the results in the user's language without inventing numbers.

## Retrieval-Augmented Generation (RAG)

### Document Corpus

The document corpus is collected from the official [NYC311 Report Problems portal](https://portal.311.nyc.gov/report-problems/). The collector targets a selected set of articles covering common topics such as noise, parking, heating, sanitation, water leaks, potholes, and street maintenance. Actual corpus size depends on available links and successfully extracted content.

`collect_311_docs.py` discovers article links, removes common HTML boilerplate, extracts text, and writes `data/nyc311_documents.json`. Each document contains a title, source URL, and text. The document snapshot is separate from the historical January 2025 SQL dataset; reporting procedures may change over time.

### Offline Indexing

```mermaid
flowchart LR
    A[NYC311 Portal] --> B[HTML Collection and Cleanup]
    B --> C[Local JSON Corpus]
    C --> D[Recursive Token Chunking]
    D --> E[Local E5 Passage Embeddings]
    E --> F[(Qdrant)]
```

| Parameter | Value |
|---|---|
| Embedding model | `intfloat/multilingual-e5-small` |
| Embedding dimensions | 384 (derived from the configured model) |
| Model sequence limit | 512 tokens |
| Embedding runtime | Sentence Transformers, CPU |
| Chunking | Recursive splitting using the E5 tokenizer |
| Chunk size | 350 tokens |
| Chunk overlap | 50 tokens (target; actual overlap depends on splitting) |
| Passage prefix | `passage: ` |
| Query prefix | `query: ` |
| Vector normalization | L2 (`normalize_embeddings=True`) |
| Similarity | Dot product (`models.Distance.DOT`) |
| Embedding batch size | 32 |
| Indexing batch size | 64 |
| Vector database | Qdrant |
| Default collection | `nyc311_documents` |
| Default retrieval | Dense top-5 |

The recursive splitter prefers paragraph boundaries, then smaller text separators. Both query and passage embeddings are normalized to unit length. For nonzero unit vectors, dot product equals cosine similarity (up to floating-point error), so the index uses dot product explicitly.

Each Qdrant point stores an embedding and payload containing `title`, `url`, `text`, and `chunk_index`. Point IDs are deterministic UUIDs derived from the source URL and chunk index. Re-indexing updates matching IDs; use a full rebuild to remove stale chunks after corpus, chunking, model, or distance-metric changes.

### Online Retrieval and Grounded Generation

```mermaid
flowchart LR
    A[User Query] --> B[Local E5 Query Embedding]
    B --> C[(Qdrant Top-K Search)]
    C --> D[Context and Source IDs]
    D --> E[LLM Answer Generation]
    E --> F[Answer and Source Links]
```

1. The classifier routes a procedural question to `rag_retrieve`.
2. The embedding service encodes the query with the `query: ` prefix and L2 normalization.
3. Qdrant returns the top-k chunks by dot-product similarity, together with their text, source metadata, and scores.
4. The workflow deduplicates chunks by URL and text, then creates a context with numbered source IDs.
5. The generation model receives the retrieved text and is instructed to answer using the supplied evidence, cite source IDs, and acknowledge insufficient information.
6. Python appends a deduplicated list of retrieved article titles and links to the final answer.

Embedding inference and synchronous Qdrant requests are run through `asyncio.to_thread()` to avoid blocking the FastAPI event loop. Retrieval uses local embeddings rather than sending documents to Groq for embedding generation. The generation model still receives retrieved document text and, for combined requests, SQL results.

### Source Citations

Example response format (illustrative, not an actual retrieved answer):

```text
The requested procedure is described in the official NYC311 guidance [1].

### Retrieved sources
- [1] <article title and original URL>
```

Source URLs are constructed from retrieved metadata rather than generated by the model. The source list represents retrieved documents, not necessarily documents that support every claim. Citation correctness and answer faithfulness require evaluation.

### Combined SQL + RAG Workflow

For requests requiring both historical statistics and reporting procedures, the classifier selects `sql_rag`. For example:

> What are the most common complaints in Brooklyn and how can I report them?

```mermaid
flowchart TD
    A[Combined Request] --> B[Preserve Original Request]
    B --> C[Extract and Validate SQL Parameters]
    C -->|Missing or invalid| D[Interrupt and Resume]
    D --> C
    C -->|Valid| E[(PostgreSQL)]
    E --> F[Ranked Complaint Categories]
    F --> G[Reporting Query per Category]
    G --> H[(Qdrant)]
    H --> I[Deduplicated Document Context]
    F --> J[Combined Answer Generation]
    I --> J
    J --> K[Statistics, Procedures and Sources]
```

The SQL workflow is reused for parameter extraction, validation, clarification, and execution. When results are grouped by complaint type, retrieval constructs a reporting query for each of the first five returned categories. Each query retrieves up to `RAG_TOP_K` chunks; duplicate chunks are removed before generation. If no category names are available, retrieval uses the preserved original request. The final model receives both SQL results and document context.

The SQL results are the source of numerical claims; the documents are the source of procedural claims. A combined answer must distinguish the January 2025 statistics from the separately collected guidance, and acknowledge categories for which the corpus does not provide reporting instructions.

## Checkpointing and Conversation History

The chat API uses LangGraph's `InMemorySaver` to retain conversation state between requests. Each conversation is identified by a client-provided `thread_id`.

- Requests with the same `thread_id` share conversation history and workflow state.
- Different thread IDs maintain independent histories.
- Only the new user message is submitted with each request; LangGraph restores the previous state.
- If a workflow is suspended, the next message is treated as its clarification response.

The current storage is process-local and is cleared when the backend restarts. Durable storage, conversation authorization, and history size limits are not implemented yet. A thread ID is not an authentication mechanism. To abandon a suspended workflow, start a new conversation with a different thread ID.

## Streaming and Streamlit Interface

Streamlit communicates with FastAPI through HTTPX and does not import or directly execute backend graph nodes.

```mermaid
flowchart LR
    A[Streamlit] -->|POST /chat/stream| B[FastAPI]
    B --> C[Chat Service]
    C --> D[LangGraph]
    D <--> E[(InMemorySaver)]
    D <--> F[(PostgreSQL)]
    D <--> Q[(Qdrant)]
    D <--> G[LLM Provider]
    D -.-> H[LangSmith]
```

The frontend uses `st.session_state` for displayed messages and the current conversation ID. A new chat creates a new UUID.

The streaming endpoint consumes `graph.astream()` and forwards text from user-facing generation nodes (`general_chat`, `sql_answer`, and `rag_answer`) through FastAPI's `StreamingResponse`. The frontend reads text chunks through HTTPX and renders them with `st.write_stream()`.

Internal structured outputs are not streamed to the user. Clarification questions are returned as complete text when no model text was streamed. For RAG and combined answers, the streaming service also sends the final source-list suffix when the accumulated streamed text matches the prefix of the stored answer.

## LangSmith Observability

LangSmith provides tracing for LangGraph workflows and LLM calls, including:

- Graph and node execution traces.
- Model inputs, outputs, and system prompts.
- Execution latency and error inspection.
- Token usage when reported by the model provider.
- Conversation-level trace grouping using thread metadata when configured.

Tracing has been verified with real chat requests. It is optional and can be enabled through environment variables.

For a project-based LangSmith workspace, configure `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=CityLensAI
```

For an agent-based workspace, use `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` instead of `LANGSMITH_PROJECT`, if required by your workspace.

Start the backend with `uv` so that `.env` is loaded into the process environment. Open [LangSmith](https://smith.langchain.com/) to inspect traces. Set `LANGSMITH_TRACING=false` to disable tracing. Keep real API keys out of version control. Traces may contain conversation content, prompts, and SQL results; avoid tracing sensitive data without appropriate controls.

## Getting Started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker and Docker Compose
- Groq API key (for cloud inference)
- LangSmith API key (optional, for tracing)
- curl (for downloading the dataset and testing the API)
- Internet access for the initial Hugging Face model download and NYC311 document collection; subsequent embedding inference runs locally

### Setup

```bash
git clone https://github.com/Oleg-Storozhev/CityLensAI.git
cd CityLensAI
uv sync --locked
cp .env.example .env
```

Set `GROQ_API_KEY` and `POSTGRES_PASSWORD` in `.env`. Example local configuration (also keep the non-secret defaults in `.env.example`):

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=your_groq_api_key

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=citylens
POSTGRES_USER=citylens
POSTGRES_PASSWORD=your_local_password

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=nyc311_documents
EMBEDDING_MODEL=intfloat/multilingual-e5-small
RAG_TOP_K=5

LANGSMITH_TRACING=false
```

Never commit `.env` or actual API keys and passwords. The Compose configuration uses the local database name and user `citylens`; keep the application settings consistent with it.

### Start PostgreSQL and Qdrant

```bash
docker compose up -d --wait
docker compose ps
```

PostgreSQL 17 runs in Docker with a persistent named volume. The `sql/001_init.sql` script is executed during the initial creation of the database volume. Changes to initialization scripts are not automatically applied to existing volumes.

Qdrant runs alongside PostgreSQL with its own persistent named volume (`qdrant_data`). Open the [Qdrant Dashboard](http://localhost:6333/dashboard) to inspect collections. The collection is created by the indexing script, not by Docker Compose itself.

### Download NYC 311 Data

From the repository root, download the January 2025 dataset as CSV:

```bash
mkdir -p data

curl -fL --get \
  --max-time 900 \
  'https://data.cityofnewyork.us/resource/erm2-nwe9.csv' \
  --data-urlencode '$select=unique_key,created_date,closed_date,complaint_type,descriptor,borough,agency,status,incident_zip,latitude,longitude' \
  --data-urlencode "\$where=created_date >= '2025-01-01T00:00:00' AND created_date < '2025-02-01T00:00:00'" \
  --data-urlencode '$limit=400000' \
  -o data/nyc_311_january_2025.csv
```

The CSV column order must match the ingestion script's `COPY` column list. The requested limit is sufficient for the observed dataset size, but verify the exported row count before relying on the data. If the export times out or is incomplete, download smaller date ranges and combine them with a single header and the same column order.

Keep the local `data/` directory out of Git.

### Import the Dataset

```bash
uv run python scripts/ingest_311.py
```

The ingestion script uses PostgreSQL's `COPY FROM STDIN` to load the CSV into a temporary staging table in 1 MB chunks. It then inserts the staged records into `service_requests` using `ON CONFLICT (unique_key) DO NOTHING`, allowing the script to be rerun without duplicating previously imported records. Existing records are not updated.

```mermaid
flowchart LR
    A[NYC Open Data] --> B[Local CSV]
    B -->|COPY FROM STDIN| C[Temporary staging table]
    C -->|INSERT ON CONFLICT DO NOTHING| D[(service_requests)]
```

Observed local import result:

```text
File: nyc_311_january_2025.csv
Size: 58.02 MB
Loading CSV into PostgreSQL...
Transferred: 58.02 / 58.02 MB (100.00%)
Importing records...

Ingestion completed.
Inserted records: 348,141
Elapsed time: 6.18 seconds
```

The source API previously reported 348,241 records, of which 100 had already been imported using an earlier JSON-based ingestion script. The observed CSV import inserted the remaining 348,141 records. This timing measures local CSV ingestion, not the initial download, and is not a general performance guarantee.

### Verify the Database

```bash
docker compose exec postgres psql -U citylens -d citylens
```

```sql
SELECT COUNT(*) AS total, MIN(created_date), MAX(created_date)
FROM service_requests;
```

The expected total for the observed snapshot is 348,241 rows, with creation dates in January 2025. The source dataset may change over time, so the count is a reference rather than a permanent invariant.

Exit `psql` using `\q`.

### Collect and Index NYC311 Documents

From the repository root, with Qdrant running:

```bash
uv run python scripts/collect_311_docs.py
uv run python scripts/index_311.py
```

The first command exports the selected articles to `data/nyc311_documents.json`. Inspect the collected article count and sample texts before indexing: the portal can change its HTML structure and article titles. The second command downloads the configured E5 model if needed, chunks the corpus, and upserts normalized embeddings and payloads into Qdrant.

To rebuild the RAG collection after changing the document corpus, embedding model, chunking, or similarity metric:

```bash
uv run python scripts/index_311.py --rebuild
```

**Warning:** `--rebuild` deletes and recreates the configured Qdrant collection. It does not delete PostgreSQL data. Use it in particular if migrating an existing cosine collection to dot product.

Check the collection through the dashboard or API:

```bash
curl http://localhost:6333/collections/nyc311_documents
```

For the default settings, verify a nonempty collection with 384-dimensional vectors and `Dot` distance. Compare its point count with the indexing script output. Keep the local JSON corpus and CSV out of Git.

### Run the Application

Start the backend and frontend in separate terminals.

**Terminal 1 — FastAPI:**

```bash
uv run --env-file .env python -m citylens.api
```

**Terminal 2 — Streamlit:**

```bash
uv run streamlit run frontend/app.py
```

| Service | URL |
|---|---|
| Streamlit | <http://localhost:8501> |
| FastAPI | <http://localhost:9999> |
| Swagger UI | <http://localhost:9999/docs> |
| Qdrant Dashboard | <http://localhost:6333/dashboard> |
| LangSmith | <https://smith.langchain.com/> |

The frontend backend URL can be configured with `CITYLENS_API_URL` (defaults to `http://localhost:9999`).

## Examples

### General Conversation

```text
User: My name is Alex.
User: What is my name?
```

Both messages in the same conversation should share context.

### SQL Analytics

Try these prompts in Streamlit:

| Prompt | Expected operation |
|---|---|
| How many service requests were reported in January 2025? | Count all matching requests |
| How many noise complaints were reported in Manhattan? | Count with borough and category filters |
| Show me the five most common complaint types in Brooklyn. | Top 5 grouped by complaint type |
| Which borough had the most service requests? | Top 1 grouped by borough |
| Compare the number of service requests by borough. | Grouped count |
| What was the average resolution time in hours? | Average valid resolution duration |
| How many requests were reported on January 15, 2025? | Count within a single day |
| Show me the top 5 in Manhattan. | Clarification interrupt if the grouping is unspecified |
| How many requests were reported in 2024? | Date-range validation and clarification |

These are intended behavior examples; exact wording, classification, and model-generated answers may vary. Only the SQL query results determine the actual statistics.

### RAG: Official Reporting Procedures

Try the following prompts after indexing the document corpus:

| Prompt | Expected behavior |
|---|---|
| How can I report a noisy neighbor in New York City? | Retrieve noise-related guidance and source links |
| What are the heating requirements for residential buildings? | Retrieve heating-related documentation |
| How do I report a blocked driveway? | Retrieve parking and driveway reporting procedures |
| How can I report a pothole on a city street? | Retrieve street-maintenance guidance |
| How do I report illegal dumping? | Retrieve sanitation guidance |
| What should I do if a streetlight is not working? | Retrieve streetlight complaint documentation |
| Can I report a noise complaint anonymously? | Answer only if supported by the retrieved documents |
| Як повідомити про незаконне паркування в Нью-Йорку? | Multilingual retrieval and Ukrainian-language answer |
| How do I renew a passport in Canada? | Acknowledge lack of relevant NYC311 evidence if routed to RAG |

### Combined SQL + RAG

| Prompt | Expected behavior |
|---|---|
| What are the most common complaints in Brooklyn and how can I report them? | Rank complaint categories, then retrieve reporting guidance for them |
| Show me the three most common complaint types in Manhattan and explain how to report each one. | Top-3 SQL results plus corresponding documents |
| How many noise complaints were reported in Queens and how can I report noise? | Filtered SQL count plus procedural retrieval |
| What were the five most frequent complaints in January 2025, and which NYC311 articles explain how to report them? | Historical rankings and source-linked instructions |

A combined request can also trigger clarification. Try these messages in the same chat:

```text
User: Show me the top five in Brooklyn and explain how to report them.
Assistant: What would you like to group the results by?
User: By complaint type.
Assistant: <SQL rankings and retrieved reporting procedures with sources>
```

This is an illustrative sequence if the grouping is not inferred by the model. Start a new chat to abandon an active clarification. Exact model routing, questions, and answers may vary. No numerical or procedural answers in these examples are fabricated as actual query results.

### Verify an Analytics Answer with SQL

For a request such as:

> Show me the five most common complaint types in Manhattan in January 2025.

Run the equivalent query directly in PostgreSQL:

```sql
SELECT complaint_type, COUNT(*) AS total
FROM service_requests
WHERE borough = 'MANHATTAN'
  AND created_date >= '2025-01-01'
  AND created_date < '2025-02-01'
GROUP BY complaint_type
ORDER BY total DESC, complaint_type ASC NULLS LAST
LIMIT 5;
```

Compare the database results with the assistant's response to check numerical accuracy.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/chat` | Send a message and receive a complete JSON response |
| POST | `/chat/stream` | Send a message and receive a plain-text stream |

### Health Check

```bash
curl http://localhost:9999/health
```

### Stateful Chat

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"My name is Alex.","thread_id":"demo-001"}'
```

Continue the same conversation:

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What is my name?","thread_id":"demo-001"}'
```

The non-streaming response has the following structure:

```json
{"message":"Your name is Alex."}
```

The example response is illustrative. Use a different `thread_id` to start an independent conversation.

### Streaming SQL Analytics

```bash
curl -N -X POST http://localhost:9999/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"How many noise complaints were reported in Manhattan?","thread_id":"demo-sql-001"}'
```

The `-N` option disables curl's output buffering. The endpoint returns `text/plain` rather than a JSON response or SSE events.

### Streaming RAG and Combined SQL + RAG

```bash
curl -N -X POST http://localhost:9999/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"How can I report a noisy neighbor?","thread_id":"demo-rag-001"}'
```

```bash
curl -N -X POST http://localhost:9999/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"What are the most common complaints in Brooklyn and how can I report them?","thread_id":"demo-combined-001"}'
```

Both workflows also support the non-streaming `/chat` endpoint. Source links are part of the response text, not a separate API field.

### Interrupt and Resume via API

Send an incomplete analytics request:

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Show me the top 5 in Manhattan.","thread_id":"demo-resume-001"}'
```

Expected clarification when the grouping is missing:

```json
{"message":"What would you like to group the results by?"}
```

Resume with the same `thread_id`:

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"By complaint type.","thread_id":"demo-resume-001"}'
```

The backend resumes the suspended SQL workflow, validates the updated parameters, executes the query, and returns a natural-language answer. The same resume mechanism also works with `/chat/stream`.

## Testing and Code Quality

The test suite covers application settings, API endpoints, LLM initialization, graph nodes, conversation history, streaming, structured output, SQL parameter validation, query construction, interrupt/resume behavior, RAG context construction, source deduplication, retrieval, and combined SQL + RAG orchestration.

LLM calls, SQL result retrieval, and RAG search are mocked in workflow tests to keep them independent of external inference services, embedding model downloads, PostgreSQL, and Qdrant. SQL query construction tests also check parameter binding and grouping. Actual database execution can be verified manually using the SQL examples above.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest --cov=citylens
```

Run SQL and RAG workflow tests separately:

```bash
uv run pytest tests/test_sql.py tests/test_rag.py -v
```

GitHub Actions runs automated code quality checks and tests. To enable local Git hooks:

```bash
uv run pre-commit install
```

Ensure all temporarily skipped chat tests are restored, obsolete placeholder assertions are removed or updated, and all checks pass before merging the release branch. Mock-based workflow tests do not measure retrieval relevance, factual accuracy, or citation faithfulness. Real-service integration tests and LLM quality evaluation remain planned. No test-pass count or coverage score is asserted for this release without a verified run.

## Current Limitations

- Analytics covers requests created in January 2025 only.
- Only the documented aggregation operations, filters, and grouping fields are supported.
- Category matching uses case-insensitive substring matching, not semantic search or a canonical category taxonomy.
- SQL answer generation is model-based; numerical accuracy is not guaranteed by prompting alone.
- Clarification questions generated by the validation logic are currently in English.
- An active interrupt treats the next message as a clarification; start a new chat to abandon it.
- Checkpoints are stored in memory and are lost on backend restart.
- The UI does not restore earlier conversations after a browser reload.
- Plain-text streaming has no dedicated error-event protocol for partial responses.
- RAG covers a selected NYC311 document snapshot; collection completeness and extraction quality may vary.
- Retrieval uses dense top-k without a relevance threshold, hybrid search, reranking, or adaptive retrieval. Ordinary RAG searches only the latest user message, without conversational query rewriting.
- Combined retrieval searches at most the first five complaint categories; additional categories may lack procedural coverage.
- Model-generated claims and inline source IDs can still be incorrect. Retrieved source links are not proof of citation faithfulness.
- Document refresh and stale-chunk cleanup require manual recollection and a collection rebuild.
- User authentication, persistent checkpoints, a dedicated read-only database role, connection pooling, and production deployment are not implemented yet.

## Roadmap

- **Phase 1 — Project Foundation (MVP):** Python packaging, configuration, API, CI, linting, typing, and testing.
- **Phase 2 — LLM Engineering (MVP):** provider factory, LangGraph, checkpoints, tracing, Streamlit, streaming, and structured intent routing.
- **Phase 3 — SQL Analytics (MVP):** PostgreSQL, CSV ingestion, parameter extraction, slot filling, interrupts, resume, parameterized SQL, answer generation, and workflow tests.
- **Phase 4 — RAG (MVP):** NYC 311 document collection, preprocessing, chunking, multilingual E5 embeddings, Qdrant, dense retrieval, grounded answers, source citations, and combined SQL + RAG workflows.
- **Phase 5 — LLMOps & Production (next):** persistent checkpoint storage, context management, structured logging, metrics, dashboards, evaluation datasets, regression testing, security, and deployment.
- **Phase 6 — Advanced RAG & Research (planned):** local model benchmarking, hybrid search, reranking, dynamic top-k, query transformation, adaptive/corrective/agentic RAG, and quality/latency benchmarks.

Version 1.0.0 defines the MVP scope (Phases 1–4). Release verification includes a full CI run and manual checks of all four workflows, interrupt/resume, streaming, source links, and database contents. The next development phase is **LLMOps & Production**, followed by advanced RAG and retrieval research.
