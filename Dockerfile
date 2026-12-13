FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME="/home/citylens/.cache/huggingface"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

RUN uv sync \
    --locked \
    --no-dev \
    --no-install-project

COPY src ./src
COPY frontend ./frontend
COPY scripts ./scripts

RUN uv sync \
    --locked \
    --no-dev \
    --no-editable

RUN useradd --create-home citylens \
    && mkdir -p /app/data /home/citylens/.cache/huggingface \
    && chown -R citylens:citylens \
        /app/data /home/citylens

USER citylens

EXPOSE 9999 8501

CMD ["python", "-m", "citylens.api"]