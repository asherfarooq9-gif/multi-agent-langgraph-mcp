# python:3.12-slim, multi-arch index digest (verified against the registry; see README "Refreshing pins")
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    AGENTFLOW_CHECKPOINT_KEY_PATH=/app/data/checkpoint.key
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-deps .

RUN useradd --create-home --uid 10001 agent && mkdir -p /app/data /app/outputs && chown -R agent /app/data /app/outputs
USER agent

# The default command is the offline demo (scripted fake model, real MCP server subprocess).
HEALTHCHECK --interval=30s --timeout=10s --retries=2 \
  CMD python -c "import agentflow, mcp, langgraph" || exit 1
CMD ["python", "scripts/demo.py"]
