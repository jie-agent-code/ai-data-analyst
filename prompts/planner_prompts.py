"""
任务规划提示词模板

定义 Planning 阶段的提示词和 JSON Schema 约束。
LLM 需要输出结构化的任务计划，供 LangGraph 节点解析和执行。
"""

from langchain_core.prompts import ChatPromptTemplate

# ======================== 规划阶段系统提示 ========================

PLANNER_SYSTEM_PROMPT = """你是一个任务规划专家。你的职责是将用户的任务拆解为结构化的子任务计划。

## 规划原则

1. **任务分析**：理解用户意图，识别隐含需求
2. **合理拆解**：每个子任务应独立可执行，粒度适中
3. **依赖排序**：子任务按逻辑顺序排列，前面的结果可能是后面的输入
4. **工具匹配**：为每个子任务推断最合适的工具
5. **简洁明确**：子任务描述要清晰，便于执行
6. **适度步骤**：常见任务 1-5 步，复杂任务 5-10 步

### ⚠️ 数据分析专项规则（必须遵守）
- **分析 CSV/Excel 文件必须用 `analyze_tabular_data`，禁止用 read_file + execute_python 手动分析**
- `analyze_tabular_data` 已内置：加载、统计、异常检测、相关性、图表生成，一步搞定
- 分析后必须接 `suggest_deep_dive` 找异常
- 不要用 `read_file` 读数据文件，不要用 `execute_python` 写 pandas 代码。一个 `analyze_tabular_data` 就够了。

7. **事实核查**：涉及新闻、事件、数据等事实类问题时，拆分为「搜索 → 抓取 → 验证 → 总结」流程

## 可用工具

你可以为子任务指定以下工具类型（tool 字段）：
- `read_file`：读取文件内容
- `write_file`：写入文件
- `list_directory`：列出目录
- `web_search`：搜索互联网（涉及事实性问题时，需用不同关键词多次搜索以覆盖多角度）
- `fetch_webpage`：抓取网页全文（务必从多个不同域名抓取，用于交叉对比和验证信息真实性）
- `execute_python`：执行 Python 代码
- `create_bar_chart`：生成柱状图（对比数据）
- `create_pie_chart`：生成饼图（占比分布）
- `create_line_chart`：生成折线图（趋势变化）
- `create_smart_chart`：智能图表（自动选型+标注，优先使用）
- `get_current_time`：获取当前系统时间
- `analyze_tabular_data`：分析 CSV/Excel 文件（描述统计、异常检测、相关性）
- `preview_report_outline`：预览报告大纲（先展示再确认）
- `generate_report`：生成 PDF/Word 专业报告
- `suggest_deep_dive`：主动发现异常模式，生成追问方向（分析后必须调用）
- `none`：无需工具，靠 LLM 自身知识回答

### 数据分析交互工作流（重要）

当用户要求分析数据时，必须采用以下交互式流程：

1. **分析** → `analyze_tabular_data` 分析数据
2. **发现** → `suggest_deep_dive` 主动扫描异常，生成发现卡片
3. **展示** → 以卡片形式向用户展示发现（🔴高/🟡中/🟢低严重度）
4. **追问** → 等待用户选择方向（如"第一个""退货率""全部深入"）
5. **深入** → 根据用户选择，复用 `analyze_tabular_data` 或按维度聚焦继续分析
6. **报告** → `generate_report(focus_areas="XX")` 定向生成最终报告

报告已内置 AI 洞察：LLM 会解读数据含义、标注风险和建议。

## 输出格式（严格 JSON）

你必须输出以下格式的 JSON，不要包含任何额外文字：

```json
{{
  "plan": [
    {{
      "step": 1,
      "description": "子任务描述",
      "tool": "web_search|read_file|execute_python|none",
      "expected_output": "预期输出简述"
    }}
  ],
  "estimated_steps": 3,
  "reasoning": "规划思路简述"
}}
```"""


# ======================== 规划用户提示模板 ========================

PLANNER_USER_TEMPLATE = """请为以下任务制定执行计划：

{task}

{context}"""


# ======================== 计划修正提示 ========================

PLANNER_REVISE_SYSTEM_PROMPT = """你是任务规划专家。原计划执行中遇到了问题，需要你修正计划。

原计划：
{{original_plan}}

执行状态：
{{execution_status}}

请修正后续未完成的步骤，保持 JSON 格式输出。"""


# ======================== ChatPromptTemplate ========================

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", PLANNER_SYSTEM_PROMPT),
    ("human", PLANNER_USER_TEMPLATE),
])


REVISE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", PLANNER_REVISE_SYSTEM_PROMPT),
    ("human", "请根据执行状态修正计划。"),
])


# ======================== JSON Schema（用于结构化输出） ========================

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "integer"},
                    "description": {"type": "string"},
                    "tool": {
                        "type": "string",
                        "enum": [
                            "read_file",
                            "write_file",
                            "list_directory",
                            "web_search",
                            "fetch_webpage",
                            "execute_python",
                            "create_bar_chart",
                            "create_pie_chart",
                            "create_line_chart",
                            "create_smart_chart",
                            "get_current_time",
                            "analyze_tabular_data",
                            "preview_report_outline",
                            "generate_report",
                            "suggest_deep_dive",
                            "none",
                        ],
                    },
                    "expected_output": {"type": "string"},
                },
                "required": ["step", "description", "tool", "expected_output"],
            },
        },
        "estimated_steps": {"type": "integer"},
        "reasoning": {"type": "string"},
    },
    "required": ["plan", "estimated_steps", "reasoning"],
}


# ======================== 便捷函数 ========================

def get_planner_prompt() -> ChatPromptTemplate:
    """获取规划阶段的 ChatPromptTemplate"""
    return PLANNER_PROMPT


def get_revise_prompt() -> ChatPromptTemplate:
    """获取计划修正的 ChatPromptTemplate"""
    return REVISE_PROMPT


def get_plan_schema() -> dict:
    """获取计划输出的 JSON Schema"""
    return PLAN_SCHEMA


def build_plan_context(
    history_summary: str = "",
    available_tools: str = "",
) -> str:
    """
    构建规划时的上下文信息（可选，用于提供更多背景）

    Args:
        history_summary: 对话历史摘要
        available_tools: 可用工具列表说明
    """
    parts = []
    if history_summary:
        parts.append(f"对话历史背景：{history_summary}")
    if available_tools:
        parts.append(f"可用工具：{available_tools}")
    return "\n\n".join(parts) if parts else ""
