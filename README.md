# CityLens AI (V0.0.5)

[![CI](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml/badge.svg)](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml)

CityLens AI is an LLM assistant for New York City urban analytics. The current implementation provides a stateful chat API. SQL-based analytics and Retrieval-Augmented Generation (RAG) are planned extensions.

## LangGraph Architecture

CityLens AI uses LangGraph to orchestrate LLM workflows and manage application state.

The current implementation includes:

- **State Management** — a custom `ChatState` extending LangGraph's `MessagesState`.
- **Message Reducers** — automatic merging of messages using `add_messages`.
- **General Chat Node** — processes conversation messages and generates responses using the configured LLM provider.
- **LLM Provider Factory** — supports Groq and Ollama. Groq inference has been tested locally; Ollama inference is not yet verified.
- **System Prompt** — defines assistant behavior, responsibilities, and limitations.
- **Asynchronous Execution** — asynchronous graph and model calls.
- **Checkpointing** — saves and restores graph state using `InMemorySaver`.
- **LangSmith Tracing** — records graph executions and LLM calls for debugging and observability.

### Current Workflow

```mermaid
graph TD
    START([START]) --> general_chat[General Chat]
    general_chat --> END([END])
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `api.py` | HTTP endpoints |
| `core/config.py` | Application configuration |
| `llm/chat.py` | Chat service and graph execution |
| `llm/factory.py` | LLM provider initialization |
| `graph/graph.py` | Graph construction, compilation, and checkpointer configuration |
| `graph/nodes/general_chat.py` | General chat node implementation |
| `state/chat.py` | Graph state definition |
| `schemas/chat.py` | API request and response schemas |

### Graph Visualization

To inspect the current graph structure:

```bash
uv run python -c "from citylens.graph.graph import graph; print(graph.get_graph().draw_mermaid())"
```

## Checkpointing and Conversation History

The chat API uses LangGraph's `InMemorySaver` to retain conversation state between requests. Each conversation is identified by a client-provided `thread_id`.

```mermaid
flowchart LR
    A[Client] --> B[FastAPI]
    B --> C[LangGraph]
    C <--> D[(InMemorySaver)]
    C --> E[LLM]
    E --> C
```

- Requests with the same `thread_id` share conversation history.
- Different thread IDs maintain independent histories.
- Only the new user message is submitted with each request; LangGraph restores the previous state.

The current storage is process-local and is cleared when the backend restarts. Durable storage, conversation authorization, and history size limits are not implemented yet. A thread ID is not an authentication mechanism.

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

For an agent-based workspace, use `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT` instead of `LANGSMITH_PROJECT`. Use the agent ID provided by your workspace.

Start the backend with `uv` so that `.env` is loaded into the process environment:

```bash
uv run --env-file .env python -m citylens.api
```

Open [LangSmith](https://smith.langchain.com/) to inspect traces. Set `LANGSMITH_TRACING=false` to disable tracing. Keep real API keys out of version control. Traces may contain conversation content and prompts; avoid tracing sensitive data without appropriate controls.

## Getting Started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Groq API key (for cloud inference)
- LangSmith API key (optional, for tracing)

### Setup

```bash
git clone https://github.com/Oleg-Storozhev/CityLensAI.git
cd CityLensAI
uv sync --locked
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`. To use the default Groq model, keep `LLM_PROVIDER=groq` and `LLM_MODEL=openai/gpt-oss-20b`.

```bash
uv run --env-file .env python -m citylens.api
```

Swagger UI: <http://localhost:9999/docs>

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/chat` | Send a message to a conversation |

Example:

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "My name is Alex.", "thread_id": "demo-001"}'
```

Continue the same conversation:

```bash
curl -X POST http://localhost:9999/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is my name?", "thread_id": "demo-001"}'
```

The second request should use the history from the first. To start a new conversation, use a different `thread_id`.

## Testing and Code Quality

The project includes tests for API endpoints, LLM initialization, individual graph nodes, and graph execution. External LLM calls are mocked to keep automated tests independent of external inference services.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=citylens
```

GitHub Actions runs automated code quality checks and tests. To enable local Git hooks:

```bash
uv run pre-commit install
```

## Planned Extensions

- Streamlit chat interface.
- Intent classification and conditional routing.
- Structured output and slot filling.
- SQL-based analytics using NYC 311 data.
- Retrieval-Augmented Generation (RAG).
- Persistent checkpoint storage and context management.
- LangSmith evaluation datasets and regression testing.
- Application metrics, structured logging, and deployment.
