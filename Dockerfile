FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# 可选：构建时指定 pypi 镜像，国内建议 build-arg UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG UV_INDEX_URL=https://pypi.org/simple
ENV UV_DEFAULT_INDEX=${UV_INDEX_URL}
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group eval --no-install-project
COPY src ./src
COPY data ./data
COPY demo ./demo
COPY static ./static
RUN uv sync --frozen --no-dev --group eval

FROM python:3.12-slim
WORKDIR /app
# 先建用户，再用 COPY --chown 直接赋权：避免对包含 2 万+ 文件的 .venv
# 递归 chown（overlay 下会触发大量 copy-up，既慢又让镜像层膨胀）。
RUN useradd --create-home --uid 10001 appuser
COPY --from=builder --chown=appuser:appuser /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8080 8082
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"
CMD ["uvicorn", "agentlab.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
