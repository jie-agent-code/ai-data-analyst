# 📖 使用文档

## 快速开始

```bash
# 1. 安装
pip install -e ".[web]"

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY（或 DeepSeek/Anthropic）

# 3. 启动 Web UI
$env:PYTHONPATH = "项目父目录路径"
chainlit run ui/app.py --port 8000

# 4. 浏览器打开 http://localhost:8000
```

## 三种运行方式

| 模式 | 命令 | 适用场景 |
|------|------|---------|
| Web UI | `chainlit run ui/app.py` | 日常使用、演示 |
| CLI | `python main.py` | 终端操作 |
| 仪表盘 | `streamlit run ui/dashboard.py` | 数据可视化看板 |

## Web UI 命令

在聊天框输入以 `/` 开头的命令：

| 命令 | 说明 |
|------|------|
| `/新对话` | 新建会话 |
| `/历史` | 查看历史对话列表 |
| `/加载 1` | 加载第 1 条历史对话 |
| `/删除 1` | 删除第 1 条历史对话 |
| `/规划` | 切换 Plan-and-Execute 模式 |

## 核心功能演示

### 1. 数据分析 + AI 洞察

上传 CSV/Excel 到 `workspace/` 目录，然后问：

```
分析 workspace/sales_data.csv
```

Agent 会自动：
- 📊 统计描述（均值、中位数、标准差、分布）
- 🔍 异常检测（IQR 方法）
- 📈 相关性分析（Top 5 相关对）
- 📉 自动生成图表（分布直方图 + 箱线图）
- 🤖 AI 洞察（LLM 解读数据含义，给出业务建议）
- 🔴 主动发现异常模式（跨维度对比、趋势突变、指标矛盾）

### 2. 智能图表

```
生成退货率的智能图表
```

Agent 自动选择最优图表类型并标注关键数据点。

### 3. 生成专业报告

```
生成 PDF 报告，重点看利润和退货率
```

报告包含：
- 封面（标题 + 时间戳）
- AI 洞察章节
- 嵌入的分析图表
- 综合建议

### 4. 迭代深入

```
华南退货率异常，拆到产品维度看看
```

Agent 利用上下文继续深入，不从头分析。

### 5. 联网搜索 + 多源验证

```
帮我查一下 Python 3.13 新特性，多个来源对比
```

Agent 会：
1. 多次搜索（不同关键词）
2. 抓取 2-3 个不同来源
3. 交叉验证
4. 标注可信度（⭐1-5）

### 6. 代码执行

```
用 Python 计算 1 到 1000 的完数
```

### 7. 文件操作

```
在 workspace 创建 Python 学习路线.md，分 5 个阶段
```

## Plan-and-Execute 模式

输入 `/规划` 切换到此模式，复杂任务自动拆解：

```
用户: 分析销售数据，看看季度趋势，重点查华南异常，最后出 PDF 报告

Planner 自动拆解:
  Step 1: analyze_tabular_data     → 分析数据
  Step 2: create_smart_chart       → 季度趋势图
  Step 3: 深入分析华南数据
  Step 4: generate_report          → 生成报告
```

## 配置说明

编辑 `.env` 文件：

```ini
# LLM 提供商（openai / deepseek / anthropic / ollama / siliconflow）
LLM_PROVIDER=openai

# OpenAI
OPENAI_API_KEY=sk-your-key
OPENAI_MODEL_NAME=gpt-4o

# DeepSeek（独立配置，优先级高于 OpenAI 配置）
DEEPSEEK_API_KEY=sk-your-key
DEEPSEEK_MODEL_NAME=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1

# SiliconFlow（国产模型聚合平台）
SILICONFLOW_API_KEY=sk-your-key
SILICONFLOW_MODEL_NAME=deepseek-ai/DeepSeek-V3
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1

# Anthropic
ANTHROPIC_API_KEY=sk-ant-your-key
ANTHROPIC_MODEL_NAME=claude-sonnet-4-20250514

# Ollama（本地模型）
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL_NAME=llama3.1

# Agent 行为
AGENT_MAX_ITERATIONS=15
AGENT_TEMPERATURE=0.7

# 工具配置
TOOL_FILE_WORKSPACE=./workspace
TOOL_CODE_TIMEOUT=30
```

## 可用工具（19 个）

| 工具 | 功能 |
|------|------|
| `read_file` / `write_file` / `list_directory` | 文件读写 |
| `web_search` / `fetch_webpage` | 网络搜索 |
| `execute_python` | Python 代码执行 |
| `get_current_time` | 时间查询 |
| `create_bar_chart` / `create_pie_chart` / `create_line_chart` | 传统图表 |
| `create_smart_chart` | 智能图表（自动选型+标注） |
| `analyze_tabular_data` | CSV/Excel 分析 |
| `compare_files` | 文件对比 |
| `research_and_write` | 主题研究写文章 |
| `batch_process_pdfs` | 批量 PDF 处理 |
| `generate_report` | 生成 PDF/Word 报告 |
| `preview_report_outline` | 预览报告大纲 |
| `suggest_deep_dive` | 主动发现异常 |
| `scan_workspace` | 扫描工作区 |

## Docker 部署

```bash
docker-compose up -d
```

## 常见问题

**Q: 启动报 `No module named 'agent'`？**
A: 设置 PYTHONPATH 指向项目父目录：
```powershell
$env:PYTHONPATH = "项目父目录的绝对路径"
```

**Q: 图表中文乱码？**
A: 安装中文字体（Windows 自带，Linux 需要安装 WenQuanYi Micro Hei）

**Q: 如何切换模型？**
A: 修改 `.env` 中 `LLM_PROVIDER`，或 Web UI 中通过配置文件切换
