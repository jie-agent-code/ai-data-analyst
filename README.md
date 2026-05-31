# 🤖 Python AI Agent

基于 **LangChain + LangGraph** 构建的智能任务助手，支持多 LLM 提供商、流式对话、任务规划和工具调用。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-green)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)](https://langgraph.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## ✨ 功能特性

| 特性 | 说明 |
|------|------|
| 🧠 **多模型支持** | OpenAI / DeepSeek / Anthropic / Ollama，一键切换 |
| 🔍 **联网搜索** | DuckDuckGo 实时搜索 + 多源交叉验证 + 可信度标注 |
| 📄 **文件操作** | 安全沙箱内的文件读写、目录浏览，含路径穿越防护 |
| 🐍 **代码执行** | Python 沙箱，AST 级安全校验，禁止危险操作 |
| 📊 **数据可视化** | 柱状图/饼图/折线图自动生成（matplotlib） |
| 📋 **任务规划** | 复杂任务自动拆解为子步骤，逐步执行，支持失败重规划 |
| 🔄 **容错重试** | 指数退避重试（最多 3 次，间隔翻倍），网络抖动不阻断流程 |
| 💬 **Web UI** | Chainlit 现代化聊天界面，流式输出 + 工具调用可视化 |
| 💾 **会话管理** | 自动持久化、历史会话恢复、多会话切换 |
| 🔌 **MCP 协议** | 支持 Model Context Protocol，可扩展接入外部工具生态 |
| 🐳 **Docker 部署** | 多阶段构建，一条命令启动 |
| 🧪 **测试覆盖** | pytest 89 个用例通过，覆盖沙箱安全 / 记忆裁剪 / 重试逻辑 |

## 🏗️ 系统架构

```mermaid
graph TD
    subgraph UI["用户界面层"]
        CLI["🖥️ CLI (main.py) <br/> Rich + prompt_toolkit"]
        Web["🌐 Web UI (ui/app.py) <br/> Chainlit"]
    end

    subgraph Core["核心层 (core/)"] 
        Graph["agent_graph.py <br/> LangGraph 状态图 <br/> ReAct Agent + Planning"]
        Factory["model_factory.py <br/> LLM 工厂 <br/> OpenAI / Anthropic / Ollama"]
        Planner["planner.py <br/> 任务规划器 <br/> Plan-and-Execute"]
        Retry["retry.py <br/> 指数退避重试 <br/> 工具调用容错"]
    end

    subgraph Tools["工具层 (tools/)"]
        File["file_tools.py <br/> 文件读写/目录浏览"]
        Search["search_tools.py <br/> DuckDuckGo 搜索/网页抓取"]
        Code["code_tools.py <br/> Python 沙箱执行"]
        MCP["mcp_tools.py <br/> MCP 协议适配"]
    end

    subgraph Memory["记忆层 (memory/)"]
        Chat["chat_memory.py <br/> 滑动窗口 + 自动摘要"]
        Session["session_store.py <br/> JSON 持久化/CRUD"]
    end

    CLI --> Graph
    Web --> Graph
    Graph --> Factory
    Graph --> Planner
    Graph --> Tools
    Graph --> Memory
```

## ⚡ 5 分钟快速体验（面试官看这里）

```bash
# 1. 克隆 + 安装
git clone <repo-url>
cd python-ai-agent
pip install -e ".[web]"

# 2. 配置 Key
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY 或 DEEPSEEK 配置

# 3. 启动 Web UI
chainlit run ui/app.py
# 浏览器打开 http://localhost:8000

# 4. 试试这些（展示核心能力）
# >>> 帮我调研 Python 3.13 新特性，多源搜索对比验证
# >>> 用 Python 算 1000 以内质数，画柱状图展示每百位分布
# >>> 在 workspace 写一份 Python 学习路线.md，5 个阶段

# 5. 跑测试验证完整度
pytest tests/ -v
```

## 🚀 快速启动（详细版）

### 1. 环境要求

- Python 3.11+
- 至少一个 LLM API Key（OpenAI / Anthropic / Ollama）

### 2. 安装依赖

```bash
# 克隆项目
cd python-ai-agent

# 基础安装
pip install -e .

# 带 Web UI
pip install -e ".[web]"

# 完整安装（含 MCP + 测试工具）
pip install -e ".[all]"
```

### 3. 配置环境变量

```bash
# 复制示例配置
cp .env.example .env

# 编辑 .env，填入你的 API Key
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-your-key-here
```

### 4. 启动

**Web UI（推荐，面试演示用）**

```bash
chainlit run ui/app.py
```

打开浏览器访问 `http://localhost:8000`

**CLI 模式**

```bash
python -m agent.main
# 或
agent-cli
```

### 5. Docker 一键启动

```bash
docker-compose up -d
```

## 📖 使用示例

### 搜索 + 多源验证（核心亮点）

```
> 帮我查一下 Python 3.13 有什么重要新特性，用多个来源交叉验证，标注可信度
```

Agent 会：
1. 用不同关键词多次搜索（`web_search`）
2. 抓取 2-3 个不同来源的文档（`fetch_webpage`）
3. 对比信息一致性
4. 输出结构化结论 + 来源链接 + ⭐ 可信度标注

### 文件操作

```
> 帮我创建一个 Flask 项目骨架，生成 app.py、requirements.txt 和 README.md
```

### 代码执行

```
> 用 Python 计算斐波那契数列前 50 项，并用 ASCII 图表展示增长趋势
```

### 任务规划

```
> 帮我研究并生成一个 PyTorch 4 周学习计划：
> 1) 搜索 2024 年最佳学习路径
> 2) 整理关键知识点
> 3) 生成为 Markdown 文件
```

## 🔧 CLI 命令

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助信息 |
| `/new` | 创建新会话 |
| `/history` | 查看历史会话列表 |
| `/load <id>` | 加载指定会话 |
| `/model <name>` | 切换模型 (openai/anthropic/ollama) |
| `/tools` | 列出可用工具 |
| `/clear` | 清空当前会话记忆 |
| `/exit` | 退出程序 |

## 🧪 运行测试

```bash
# 安装测试依赖
pip install -e ".[dev]"

# 运行全部测试
pytest tests/ -v

# 运行特定模块
pytest tests/test_tools.py -v
pytest tests/test_memory.py -v
```

## ⚙️ 配置说明

全部配置通过 `.env` 文件管理，详见 `config.py`。

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `LLM_PROVIDER` | `openai` | LLM 提供商 |
| `OPENAI_API_KEY` | - | OpenAI API Key |
| `OPENAI_MODEL_NAME` | `gpt-4o` | OpenAI 模型名称 |
| `ANTHROPIC_API_KEY` | - | Anthropic API Key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 服务地址 |
| `AGENT_MAX_ITERATIONS` | `15` | 最大推理迭代次数 |
| `MEMORY_MAX_TOKENS` | `8000` | 记忆窗口 token 数 |

### MCP 协议配置

在 `.env` 中添加 `MCP_SERVERS_CONFIG`（JSON 格式）：

```bash
MCP_SERVERS_CONFIG='{"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","."]}}'
```

## 📁 项目结构

```
agent/
├── main.py              # CLI 入口
├── config.py            # 全局配置 (pydantic-settings)
├── pyproject.toml       # 项目元数据与依赖
├── Dockerfile           # Docker 多阶段构建
├── docker-compose.yml   # Docker 编排
├── core/                # 核心逻辑
│   ├── agent_graph.py   # LangGraph 状态图 (ReAct + Planning)
│   ├── model_factory.py # LLM 工厂 (OpenAI/Anthropic/Ollama)
│   ├── planner.py       # 任务规划器 (Plan-and-Execute)
│   └── retry.py         # 指数退避重试 (工具调用容错)
├── tools/               # 工具层
│   ├── file_tools.py    # 文件操作
│   ├── search_tools.py  # 网络搜索
│   ├── code_tools.py    # Python 沙箱
│   ├── chart_tools.py   # 图表生成 (matplotlib)
│   ├── time_tools.py    # 时间查询
│   └── mcp_tools.py     # MCP 协议适配
├── memory/              # 记忆层
│   ├── chat_memory.py   # 对话记忆 (滑动窗口 + 自动摘要)
│   └── session_store.py # 会话持久化
├── prompts/             # 提示词模板
│   ├── system_prompts.py    # Agent 系统提示词 + 多源验证规范
│   └── planner_prompts.py   # 任务规划提示词 + JSON Schema
├── ui/                  # Web UI
│   ├── app.py           # Chainlit 入口
│   └── chainlit.md      # 欢迎页
└── tests/               # 测试
    ├── test_model_factory.py
    ├── test_planner.py
    ├── test_tools.py
    └── test_memory.py
```

## 🎯 面试演示建议

1. **联网搜索 + 多源验证**：提问一个事实性问题，展示搜索→抓取→对比→可信度标注全流程
2. **任务规划**：给一个复杂多步骤任务，观察 Planner 自动拆解
3. **代码沙箱**：展示 Python 计算的工具调用过程
4. **文件操作**：读写文件 + 目录浏览

## 🔮 后续规划

- [ ] 多模态支持（图片理解、语音交互）
- [ ] RAG 知识库集成（向量数据库 + 文档检索）
- [ ] Multi-Agent 协作（Supervisor + Specialist）
- [ ] Human-in-the-Loop 中断确认
- [ ] GitHub Actions CI/CD

## 📄 License

MIT License
