FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=0 UV_LINK_MODE=copy
# 可选：构建时指定 pypi 镜像，国内建议 build-arg UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG UV_INDEX_URL=https://pypi.org/simple
ARG UV_FILES_URL=https://files.pythonhosted.org
ARG UV_HTTP_TIMEOUT=180
ENV UV_DEFAULT_INDEX=${UV_INDEX_URL} UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT}
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# uv.lock 里同时写死了两处境外地址：注册表 pypi.org/simple 和 wheel 直链
# files.pythonhosted.org(Fastly)。国内直连会「连上但零流量」，构建卡死。
# 在镜像内把两个域名一起换成镜像源（不改仓库里的 uv.lock）。
RUN sed -i -e "s|https://pypi.org/simple|${UV_INDEX_URL}|g" \
           -e "s|https://files.pythonhosted.org|${UV_FILES_URL}|g" uv.lock
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --group eval --no-install-project
COPY src ./src
COPY data ./data
COPY demo ./demo
COPY static ./static
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --group eval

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
