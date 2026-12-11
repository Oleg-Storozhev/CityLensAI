# CityLens AI (V0.0.5)

[![CI](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml/badge.svg)](https://github.com/Oleg-Storozhev/CityLensAI/actions/workflows/ci.yaml)

## LangGraph Architecture

CityLens AI uses LangGraph to orchestrate LLM workflows and manage application state.

The current implementation includes:

- **State Management** — a custom `ChatState` extending LangGraph's `MessagesState`.
- **Message Reducers** — automatic merging of messages using `add_messages`.
- **General Chat Node** — processes user messages and generates responses using the configured LLM provider.
- **LLM Provider Factory** — supports cloud-based inference through Groq and local inference through Ollama.
- **System Prompt** — defines assistant behavior, responsibilities, and limitations.
- **Asynchronous Execution** — non-blocking LLM inference and graph execution.

### Current Workflow

```mermaid
graph TD
    START([START]) --> general_chat[General Chat]
    general_chat --> END([END])
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `llm/chat.py` | Chat service and graph execution |
| `llm/factory.py` | LLM provider initialization |
| `graph/graph.py` | Graph construction and compilation |
| `graph/nodes/general_chat.py` | General chat node implementation |
| `state/chat.py` | Graph state definition |
| `schemas/chat.py` | API request and response schemas |

### Graph Visualization

To inspect the current graph structure:

```bash
uv run python -c "from citylens.graph.graph import graph; print(graph.get_graph().draw_mermaid())"
```

### Testing

The implementation includes tests for API endpoints, LLM initialization, message reducers, individual graph nodes, and graph execution.

External LLM calls are mocked during automated testing to ensure deterministic results without requiring API credentials.

### Planned Extensions

- Conversation history and checkpointing
- Intent classification and conditional routing
- SQL-based analytics
- Retrieval-Augmented Generation (RAG)
- LangSmith tracing and evaluation

The current workflow processes each request independently. Persistent conversation history is not yet implemented.
