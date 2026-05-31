# ===== 构建阶段 =====
FROM python:3.11-slim AS builder

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc curl \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY pyproject.toml .

# 安装项目依赖到临时目录
RUN pip install --no-cache-dir --prefix=/install \
    langchain-core langchain-openai langgraph \
    pydantic pydantic-settings \
    httpx duckduckgo-search tiktoken \
    chainlit

# ===== 运行阶段 =====
FROM python:3.11-slim

WORKDIR /app

# 从构建阶段复制安装的包
COPY --from=builder /install /usr/local

# 复制项目文件
COPY agent/ ./agent/
COPY ui/ ./ui/
COPY .chainlit/ ./.chainlit/
COPY pyproject.toml .

# 创建必要目录
RUN mkdir -p sessions workspace

# 暴露 Chainlit 默认端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# 启动 Chainlit Web UI
CMD ["chainlit", "run", "ui/app.py", "--host", "0.0.0.0", "--port", "8000"]
