# 🤖 Python AI Agent

基于 **LangChain + LangGraph** 构建的智能任务助手，支持多 LLM 提供商、流式对话、任务规划和工具调用。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-green)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)](https://langgraph.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## ✨ 功能特性

| 特性 | 说明 |
|------|------|
| 🧠 **多模型支持** | OpenAI / DeepSeek / Anthropic / Ollama / SiliconFlow，一键切换 |
| 🤖 **AI 数据分析** | CSV/Excel 上传 → 自动统计 + AI 洞察 + 主动发现异常 + 追问引导 |
| 📄 **智能报告** | 分析后自动编排 PDF/Word 专业报告，内含 LLM 编写的业务解读 |
| 🔍 **主动探索** | 规则引擎自动扫描跨维度异常、趋势突变、指标矛盾，生成发现卡片 |
| 📊 **智能图表** | 自动选型（柱/折/饼/直方/箱线）+ 标注峰值/趋势线/异常值 |
| 🔍 **联网搜索** | DuckDuckGo 实时搜索 + 多源交叉验证 + 可信度标注 |
| 📄 **文件操作** | 安全沙箱内的文件读写、目录浏览，含路径穿越防护 |
| 🐍 **代码执行** | Python 沙箱，AST 级安全校验，禁止危险操作 |
| 📋 **任务规划** | Plan-and-Execute 模式，复杂任务自动拆解，支持失败重规划 |
| 🔄 **容错重试** | 指数退避重试（最多 3 次，间隔翻倍），网络抖动不阻断流程 |
| 💬 **Web UI** | Chainlit 现代化聊天界面，流式输出 + 工具调用可视化 |
| 💾 **会话管理** | 自动持久化、历史会话恢复、多会话切换 |
| 🔌 **MCP 协议** | 支持 Model Context Protocol，可扩展接入外部工具生态 |
| 🐳 **Docker 部署** | 多阶段构建，一条命令启动 |
| 🧪 **测试覆盖** | 92 个用例，覆盖沙箱安全 / 记忆裁剪 / 重试逻辑 / 发现引擎 |
| ✍️ **内容生成** | 主题研究自动写文章 + PDF 批量结构化摘要 |

## 🏗️ 系统架构

```mermaid
graph TD
    subgraph UI["用户界面层"]
        CLI["🖥️ CLI (main.py) <br/> Rich + prompt_toolkit"]
        Web["🌐 Web UI (ui/app.py) <br/> Chainlit"]
        Dashboard["📊 仪表盘 (ui/dashboard.py) <br/> Streamlit"]
    end

    subgraph Core["核心层 (core/)"]
        Graph["agent_graph.py <br/> LangGraph 状态图 <br/> ReAct + Plan-and-Execute"]
        Factory["model_factory.py <br/> LLM 工厂 <br/> 5 种 Provider"]
        Planner["planner.py <br/> 任务规划器"]
        Retry["retry.py <br/> 指数退避重试"]
    end

    subgraph Pipelines["🧠 AI 流水线层 (core/pipelines/)"]
        DataP["data_pipeline.py <br/> 自动统计+图表"]
        InsightP["insight_pipeline.py <br/> LLM 洞察生成"]
        DiscoveryP["discovery_pipeline.py <br/> 主动发现引擎"]
        SmartChart["smart_chart.py <br/> 智能图表选型+标注"]
        ReportP["report_orchestrator.py <br/> 分析→报告自动编排"]
    end

    subgraph Tools["工具层 (tools/) 19个工具"]
        File["file_tools.py"]
        Search["search_tools.py"]
        Code["code_tools.py"]
        Chart["chart_tools.py + smart_chart_tools.py"]
        Data["data_tools.py + discovery_tools.py"]
        Report["report_tools.py"]
    end

    subgraph Memory["记忆层 (memory/)"]
        Chat["chat_memory.py <br/> 滑动窗口 + 自动摘要"]
        Session["session_store.py <br/> JSON 持久化"]
    end

    CLI --> Graph
    Web --> Graph
    Dashboard --> Graph
    Graph --> Pipelines
    Graph --> Tools
    Graph --> Memory
```

### 核心差异化：AI 数据分析闭环

```
用户上传 CSV
    ↓
DataPipeline (统计 + 图表)
    ↓
InsightPipeline (LLM 写洞察: "利润增速放缓，建议...")
    ↓
DiscoveryPipeline (自动发现异常: 🔴 华南退货率是华东2倍)
    ↓
ReportOrchestrator (编排为 PDF/Word 专业报告)
    ↓
Agent 展示发现卡片 + 追问: "退货率异常要深入看吗？"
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

# 6. （可选）启动可视化仪表盘
streamlit run ui/dashboard.py
# 浏览器打开 http://localhost:8501，上传 CSV/Excel 体验数据分析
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

## 📖 Demo 演示（数据分析核心流程）

### 1. 分析数据 + AI 洞察

```
> 分析 sales_data.csv
```

Agent 输出：
```
📊 分析完成，发现几个值得关注的点：

🔴 高退货率伴随高满意度，值得警惕
   退货率=2.1% 但客户满意度=89.5
   追问：高满意度下为何仍有高退货？是否某个产品/地区拖了后腿？

🟡 退货率波动显著，可能存在突变
   标准差1.1，变异系数52%
   追问：退货率在哪个月份/产品上出现了突变？按月拆解看看？

🟡 销售额与利润强正相关 (r=0.96)
   追问：是否存在"高销售额低利润"的订单？看一下利润率分布？

想深入哪个方向？
```

### 2. 智能图表（自动选型 + 标注）

```
> 看退货率的趋势
```
→ Agent 自动选择折线图，标注峰值和趋势线

### 3. 生成专业报告

```
> 生成 PDF 报告，重点看退货率和利润
```
→ 输出 4 章专业报告，含 6 张嵌入图表 + AI 业务洞察

### 4. 迭代深入

```
> 华南退货率异常，拆到产品维度看看
```
→ Agent 利用上下文继续深入，不从头分析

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
├── core/                # 核心逻辑
│   ├── agent_graph.py   # LangGraph 状态图 (ReAct + Planning)
│   ├── model_factory.py # LLM 工厂 (5 Providers)
│   ├── planner.py       # 任务规划器 (Plan-and-Execute)
│   ├── retry.py         # 指数退避重试
│   └── pipelines/       # 🧠 AI 流水线层
│       ├── data_pipeline.py         # 数据分析
│       ├── insight_pipeline.py      # AI 洞察生成
│       ├── discovery_pipeline.py    # 主动发现引擎
│       ├── smart_chart.py           # 智能图表（选型+标注）
│       ├── report_pipeline.py       # PDF/Word 生成
│       ├── report_orchestrator.py   # 报告自动编排
│       ├── compare_pipeline.py      # 文件对比
│       └── content_pipeline.py      # 内容生成
├── tools/               # 工具层 (19个工具)
│   ├── file_tools.py    # 文件操作
│   ├── search_tools.py  # 网络搜索
│   ├── code_tools.py    # Python 沙箱
│   ├── chart_tools.py   # 基础图表
│   ├── smart_chart_tools.py  # 智能图表
│   ├── data_tools.py    # 数据分析
│   ├── discovery_tools.py    # 探索发现
│   ├── report_tools.py  # 报告生成
│   ├── workspace_tools.py    # 工作区扫描
│   └── ...
├── memory/              # 记忆层
│   ├── chat_memory.py   # 对话记忆
│   └── session_store.py # 会话持久化
├── prompts/             # 提示词模板
│   ├── system_prompts.py    # Agent 系统提示词
│   └── planner_prompts.py   # 任务规划提示词
├── ui/                  # 用户界面
│   ├── app.py           # Chainlit Web UI
│   └── dashboard.py     # Streamlit 仪表盘
└── tests/               # 测试 (92 cases)
    ├── test_discovery.py  # 发现引擎测试（新增）
    └── ...
```

## 🎯 面试演示建议

**核心亮点（讲差异化）**：
1. **AI 数据分析闭环**：上传 CSV → 自动统计 → AI 洞察 → 主动发现异常 → 追问引导 → PDF 报告。不是工具串联，是完整分析思维链
2. **主动发现引擎**：4 条规则自动扫描跨维度异常（如"华南退货率是华东 2 倍"），19 个工具，LLM 不做工具选择只做文本生成
3. **Plan-and-Execute**：复杂任务自动拆解，支持失败重规划

**演示流程**：
1. 启动 `chainlit run ui/app.py`，展示欢迎页自动扫描 workspace
2. 问「分析 sales_data.csv」，展示发现卡片 + AI 洞察
3. 追问「华南退货率」，展示上下文关联的深入分析
4. 问「生成 PDF 报告」，展示最终专业报告

## 🔮 后续规划

- [ ] 多模态支持（图片理解、语音交互）
- [ ] RAG 知识库集成（向量数据库 + 文档检索）
- [ ] Multi-Agent 协作（Supervisor + Specialist）
- [ ] Human-in-the-Loop 中断确认
- [ ] GitHub Actions CI/CD

## 📄 License

MIT License
