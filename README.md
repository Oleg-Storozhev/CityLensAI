# CityLens AI (V0.0.5)

[![CI](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml/badge.svg)](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml)

CityLens AI is an LLM-powered assistant for New York City urban analytics. It combines stateful conversation with SQL-based analysis of real NYC 311 service requests. The application uses FastAPI, Streamlit, LangGraph, PostgreSQL, and LangSmith.

The current analytics dataset covers **January 2025**. Retrieval-Augmented Generation (RAG) is the next planned extension.

## Features

- Stateful conversations with independent thread IDs and checkpointing.
- Streamlit chat interface and REST API with streaming responses.
- LLM-based intent classification and conditional workflow routing.
- Pydantic structured output for intent classification and SQL parameter extraction.
- Slot filling, parameter validation, and human-in-the-loop clarification.
- Workflow suspension and resumption using LangGraph interrupts.
- Parameterized, read-only SQL analytics over real NYC 311 data.
- Natural-language answer generation grounded in SQL results.
- LangSmith tracing for graph execution and LLM calls.
- Local PostgreSQL infrastructure through Docker Compose and bulk CSV ingestion.

## LangGraph Architecture

CityLens AI uses LangGraph to orchestrate LLM workflows and manage application state.

- **State Management** — `ChatState` extends `MessagesState` with intent, SQL parameters, validation fields, and query results.
- **Message Reducers** — automatic merging of conversation messages using `add_messages`.
- **LLM Provider Factory** — supports Groq and Ollama. Groq inference has been tested locally; Ollama inference is not yet verified.
- **Structured Output** — converts natural-language requests into Pydantic models.
- **Conditional Edges** — select the appropriate workflow and determine whether additional information is required.
- **Asynchronous Execution** — asynchronous graph, model, and database calls.
- **Checkpointing** — saves and restores graph state using `InMemorySaver`.

### Current Workflow

```mermaid
graph TD
    START([START]) --> intent[Intent Classifier]
    intent -->|general| general[General Chat]
    intent -->|sql| extract[SQL Parameter Extraction]
    intent -->|rag| rag[RAG Placeholder]
    extract --> validate[SQL Parameter Validation]
    validate -->|Missing or invalid parameters| ask[Interrupt / Ask User]
    ask -->|Resume with user response| extract
    validate -->|Valid parameters| execute[Execute Parameterized SQL]
    execute --> answer[SQL Answer Generation]
    execute <-->|Read-only query / results| postgres[(PostgreSQL)]
    general --> END([END])
    answer --> END
    rag --> END
```

The RAG route is currently a placeholder. It does not retrieve documents or claim to have accessed external sources.

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `frontend/app.py` | Streamlit chat interface and HTTP response streaming |
| `api.py` | HTTP endpoints |
| `core/config.py` | Application and database configuration |
| `llm/chat.py` | Graph execution, streaming, interrupt detection, and resume |
| `llm/factory.py` | LLM provider initialization |
| `graph/graph.py` | Graph construction, conditional edges, and checkpointer configuration |
| `graph/nodes/general_chat.py` | General conversation |
| `graph/nodes/intent.py` | Structured intent classification |
| `graph/nodes/sql.py` | SQL parameter extraction, validation, execution, and answer generation |
| `graph/nodes/pending.py` | Placeholder workflow for RAG |
| `state/chat.py` | Graph state definition |
| `state/sql.py` | SQL parameter and result types |
| `schemas/chat.py` | API request and response schemas |
| `sql/001_init.sql` | PostgreSQL table and index initialization |
| `scripts/ingest_311.py` | Bulk CSV ingestion into PostgreSQL |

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
    D <--> G[LLM Provider]
    D -.-> H[LangSmith]
```

The frontend uses `st.session_state` for displayed messages and the current conversation ID. A new chat creates a new UUID.

The streaming endpoint consumes `graph.astream()` and forwards text from user-facing generation nodes (`general_chat` and `sql_answer`) through FastAPI's `StreamingResponse`. The frontend reads text chunks through HTTPX and renders them with `st.write_stream()`.

Internal structured outputs are not streamed to the user. Clarification questions and placeholder responses are returned as complete text when no model text was streamed.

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

### Setup

```bash
git clone https://github.com/Oleg-Storozhev/CityLensAI.git
cd CityLensAI
uv sync --locked
cp .env.example .env
```

Set `GROQ_API_KEY` and `POSTGRES_PASSWORD` in `.env`. Example local configuration:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=your_groq_api_key

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=citylens
POSTGRES_USER=citylens
POSTGRES_PASSWORD=your_local_password

LANGSMITH_TRACING=false
```

Never commit `.env` or actual API keys and passwords. The Compose configuration uses the local database name and user `citylens`; keep the application settings consistent with it.

### Start PostgreSQL

```bash
docker compose up -d --wait
docker compose ps
```

PostgreSQL 17 runs in Docker with a persistent named volume. The `sql/001_init.sql` script is executed during the initial creation of the database volume. Changes to initialization scripts are not automatically applied to existing volumes.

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

The project includes tests for application settings, API endpoints, LLM initialization, graph nodes, conversation history, streaming, structured output, SQL parameter validation, query construction, and interrupt/resume behavior.

LLM calls and database result retrieval are mocked in workflow tests to keep them independent of external inference services and a running PostgreSQL instance. SQL query construction tests also check parameter binding and grouping. Actual database execution can be verified manually using the SQL examples above.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest --cov=citylens
```

Run SQL workflow tests separately:

```bash
uv run pytest tests/test_sql.py -v
```

GitHub Actions runs automated code quality checks and tests. To enable local Git hooks:

```bash
uv run pre-commit install
```

During SQL workflow development, the existing chat test module may need to be restored and its former SQL-placeholder assertions updated. Ensure all temporarily skipped tests are re-enabled before merging the branch. Real-database integration tests and LLM quality evaluation remain planned.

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
- RAG is a placeholder; document retrieval and citations are not implemented.
- User authentication, persistent checkpoints, a dedicated read-only database role, connection pooling, and production deployment are not implemented yet.

## Roadmap

- **Phase 1 — Project Foundation:** Python packaging, configuration, API, CI, linting, typing, and testing.
- **Phase 2 — LLM Engineering:** provider factory, LangGraph, checkpoints, tracing, Streamlit, streaming, and structured intent routing.
- **Phase 3 — SQL Analytics:** PostgreSQL, CSV ingestion, parameter extraction, slot filling, interrupts, resume, parameterized SQL, answer generation, and workflow tests.
- **Phase 4 — RAG:** NYC 311 document collection, preprocessing, chunking, multilingual E5 embeddings, Qdrant, dense retrieval, grounded answers, source citations, and combined SQL + RAG workflows.
- **Phase 5 — LLMOps & Production:** persistent checkpoint storage, context management, structured logging, metrics, dashboards, evaluation datasets, regression testing, security, and deployment.
- **Phase 6 — Advanced RAG & Research:** local model benchmarking, hybrid search, reranking, dynamic top-k, query transformation, adaptive/corrective/agentic RAG, and quality/latency benchmarks.

The next functional milestone is Phase 4, after Phase 3 verification and test restoration are complete.
