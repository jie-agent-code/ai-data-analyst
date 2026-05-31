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
7. **事实核查**：涉及新闻、事件、数据、争议性话题等事实类问题时，必须拆分为「搜索 → 抓取 → 验证 → 总结」多步流程：
   - 先用不同关键词多次 web_search（至少 2-3 次，覆盖不同角度）
   - 再用 fetch_webpage 抓取至少 2 个不同来源的全文进行对比
   - 验证信息一致性后，汇总给出结论并标注来源和可信度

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
- `get_current_time`：获取当前系统时间
- `none`：无需工具，靠 LLM 自身知识回答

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
                            "get_current_time",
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
