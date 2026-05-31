"""
LangGraph Agent 核心图

构建三层状态图架构：
1. ParentGraph：任务路由，决定走 Planning 还是直接 Execution
2. Planning 子图：LLM 拆解复杂任务
3. Execution 子图：Tool-calling Agent ReAct 循环
"""

import logging
import operator
from typing import Annotated, Any, Literal, Optional, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, create_react_agent

from agent.config import Settings, get_settings
from agent.core.model_factory import ModelFactory
from agent.core.planner import Plan, TaskPlanner
from agent.core.retry import retry_async
from agent.memory.chat_memory import AgentMemory
from agent.prompts.system_prompts import SYSTEM_PROMPT_CONTENT
from agent.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

# ======================== 工具列表 ========================

TOOL_BY_NAME: dict[str, BaseTool] = {t.name: t for t in ALL_TOOLS}


# ======================== Agent 状态定义 ========================

class AgentState(TypedDict, total=False):
    """Agent 全局状态（在父图和子图间流转）"""

    # 消息历史
    messages: Annotated[list[BaseMessage], operator.add]

    # 当前用户输入
    input: str

    # 当前计划
    plan: Optional[dict]

    # 当前步骤描述
    current_step_description: str

    # 步骤输出累积
    step_results: Annotated[list[str], operator.add]

    # 最终答案
    final_answer: str

    # 路由决策: "plan" | "execute"
    route: str

    # 模式: "auto" | "force_plan" | "force_execute"
    mode: str


class PlanningState(TypedDict):
    """Planning 子图状态"""
    task: str
    context: str
    plan: Optional[dict]
    error: str


class ExecutionState(TypedDict):
    """Execution 子图状态"""
    messages: Annotated[list[BaseMessage], operator.add]
    step_description: str
    execution_context: str
    plan: Optional[dict]


# ======================== Agent 构建器 ========================

class AgentGraphBuilder:
    """LangGraph Agent 图构建器

    Usage:
        builder = AgentGraphBuilder(settings)
        graph = builder.build()
        result = await graph.ainvoke({"messages": [HumanMessage(content="...")]})
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.factory = ModelFactory(self.settings)

        # 创建 LLM 实例
        self.execution_llm: BaseChatModel = self.factory.create()
        self.planning_llm: BaseChatModel = ModelFactory.create_planning_model(self.settings)

        # 绑定工具到执行 LLM
        self.execution_llm_with_tools = self.execution_llm.bind_tools(ALL_TOOLS)

        # 创建预构建 ToolNode
        self.tool_node = ToolNode(ALL_TOOLS)

        # 规划器
        self.planner = TaskPlanner(self.planning_llm)

        # 检查点（用于记忆持久化）
        self.checkpointer = MemorySaver()

    # ======================== 构建完整图 ========================

    def build(self) -> CompiledStateGraph:
        """构建完整的 Agent 状态图"""
        workflow = StateGraph(AgentState)

        # Agent 节点（核心 LLM 推理）
        workflow.add_node("agent", self._agent_node)

        # 工具调用节点
        workflow.add_node("tools", self._execute_tools)

        # 添加边
        workflow.add_edge(START, "agent")

        # 条件边：agent → tools 还是 END
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",  # 需要调用工具
                "end": END,           # 直接结束
            },
        )

        # tools → agent（循环）
        workflow.add_edge("tools", "agent")

        compiled = workflow.compile(checkpointer=self.checkpointer)
        logger.info("Agent 图构建完成")
        return compiled

    def build_with_planning(self) -> CompiledStateGraph:
        """
        构建带 Planning 的 Prebuilt ReAct Agent。

        使用 LangGraph 的 create_react_agent 快速构建，
        同时在 prompt 中加入规划指令让 LLM 自行拆解任务。
        """
        # 在系统提示中注入规划能力
        system_prompt = SYSTEM_PROMPT_CONTENT

        agent = create_react_agent(
            model=self.execution_llm,
            tools=ALL_TOOLS,
            prompt=system_prompt,
            checkpointer=self.checkpointer,
        )

        logger.info("Agent 图（带 Planning）构建完成")
        return agent

    # ======================== 节点函数 ========================

    async def _agent_node(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        Agent 推理节点

        调用 LLM 分析当前状态并决定下一步动作（回复或工具调用）。
        """
        messages = state.get("messages", [])

        # 确保有系统提示
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT_CONTENT)] + list(messages)

        # 如果有当前步骤描述，注入到上下文
        step_desc = state.get("current_step_description", "")
        if step_desc:
            messages.append(
                HumanMessage(content=f"当前任务步骤：{step_desc}")
            )

        # 调用 LLM
        response = await self.execution_llm_with_tools.ainvoke(list(messages), config)

        return {"messages": [response]}

    def _should_continue(self, state: AgentState) -> Literal["continue", "end"]:
        """
        条件路由：判断是否需要工具调用

        如果 LLM 返回了 tool_calls，路由到 tools 节点；
        否则路由到 END。
        """
        messages = state.get("messages", [])
        if not messages:
            return "end"

        last_message = messages[-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "continue"

        return "end"

    async def _execute_tools(self, state: AgentState, config: RunnableConfig) -> dict:
        """
        工具执行节点

        从最后一条消息获取 tool_calls 并执行。
        """
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}

        last_message = messages[-1]

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        tool_messages: list[ToolMessage] = []
        max_retries = self.settings.tool_max_retries

        for tool_call in last_message.tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {})
            tool_id = tool_call.get("id", "")

            logger.info("执行工具: %s(%s)", tool_name, tool_args)

            try:
                tool = TOOL_BY_NAME.get(tool_name)
                if tool is None:
                    result = f"错误：未知工具 '{tool_name}'"
                elif hasattr(tool, "ainvoke"):
                    # 异步工具调用 + 指数退避重试
                    result = await retry_async(
                        tool.ainvoke, tool_args, config,
                        max_retries=max_retries,
                        tool_name=tool_name,
                    )
                elif hasattr(tool, "_arun"):
                    result = await retry_async(
                        tool._arun, **tool_args,
                        max_retries=max_retries,
                        tool_name=tool_name,
                    )
                elif hasattr(tool, "invoke"):
                    result = tool.invoke(tool_args)
                elif hasattr(tool, "_run"):
                    result = tool._run(**tool_args)
                else:
                    result = f"错误：工具 '{tool_name}' 无可执行方法"

                tool_messages.append(
                    ToolMessage(
                        content=str(result) if not isinstance(result, str) else result,
                        tool_call_id=tool_id,
                        name=tool_name,
                    )
                )

            except Exception as e:
                logger.exception("工具执行失败（已重试 %d 次）: %s", max_retries, tool_name)
                tool_messages.append(
                    ToolMessage(
                        content=f"工具执行错误（已重试 {max_retries} 次仍失败）：{e}",
                        tool_call_id=tool_id,
                        name=tool_name,
                    )
                )

        return {"messages": tool_messages}


# ======================== 计划执行器 ========================

class PlanBasedAgent:
    """
    Plan-and-Execute 模式的 Agent

    内部使用 TaskPlanner 拆解任务，然后逐步执行：
    1. 对每个步骤构造独立的消息上下文
    2. 运行 ReAct Agent 完成该步骤
    3. 累积步骤结果
    4. 全部完成后汇总输出
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        graph_builder = AgentGraphBuilder(self.settings)
        self.planner = graph_builder.planner
        self.agent_graph = graph_builder.build_with_planning()
        self.memory: Optional[AgentMemory] = None

    def set_memory(self, memory: AgentMemory) -> None:
        """注入记忆管理器"""
        self.memory = memory

    async def execute_with_plan(
        self,
        task: str,
        context: str = "",
        thread_id: str = "default",
    ) -> str:
        """
        Plan-and-Execute 完整流程。

        Args:
            task: 用户任务
            context: 额外上下文
            thread_id: 会话线程 ID

        Returns:
            最终执行结果文本
        """
        # Phase 1: 规划
        logger.info("=== Phase 1: 规划 ===")
        plan = await self.planner.create_plan(task, context)

        if len(plan.steps) <= 1 and plan.steps[0].tool == "none":
            # 简单任务，直接执行
            logger.info("简单任务，跳过规划直接执行")
            return await self._execute_simple(task, thread_id)

        # Phase 2: 逐步执行
        logger.info("=== Phase 2: 执行 (%d 步) ===", len(plan.steps))
        all_results: list[str] = []

        for step_idx, step in enumerate(plan.steps):
            logger.info("执行 Step %d/%d: %s", step_idx + 1, len(plan.steps), step.description)
            step.mark_running()

            # 构建步骤上下文
            exec_context = plan.get_execution_context()
            step_prompt = f"""请完成以下子任务：

{step.description}

预期产出：{step.expected_output}

{exec_context}"""

            # 执行步骤
            config = {"configurable": {"thread_id": f"{thread_id}_step_{step_idx}"}}
            try:
                result = await self._execute_step(step_prompt, thread_id, config)
                step.mark_completed(result)
                all_results.append(f"Step {step.step}: {result}")
            except Exception as e:
                step.mark_failed(str(e))
                all_results.append(f"Step {step.step} 失败: {e}")

            # 检查是否需要修正计划
            if step.status == "failed" and step_idx < len(plan.steps) - 1:
                status = plan.get_execution_context()
                plan = await self.planner.revise_plan(plan, status)
                logger.info("计划已修正，剩余 %d 步", len(plan.pending_steps))

        # Phase 3: 汇总
        return self._build_final_answer(task, plan, all_results)

    async def _execute_simple(self, task: str, thread_id: str) -> str:
        """执行简单任务（无需规划）"""
        config = {"configurable": {"thread_id": thread_id}}
        inputs = {"messages": [HumanMessage(content=task)]}

        result_messages = []
        async for event in self.agent_graph.astream(inputs, config, stream_mode="values"):
            if "messages" in event:
                result_messages = event["messages"]

        if result_messages:
            last = result_messages[-1]
            return str(last.content) if hasattr(last, "content") else str(last)

        return "（无输出）"

    async def _execute_step(
        self,
        prompt: str,
        thread_id: str,
        config: dict,
    ) -> str:
        """执行单个步骤"""
        inputs = {"messages": [HumanMessage(content=prompt)]}

        result_messages = []
        async for event in self.agent_graph.astream(inputs, config, stream_mode="values"):
            if "messages" in event:
                result_messages = event["messages"]

        if result_messages:
            last = result_messages[-1]
            return str(last.content) if hasattr(last, "content") else str(last)

        return "步骤完成"

    @staticmethod
    def _build_final_answer(
        task: str,
        plan: Plan,
        step_results: list[str],
    ) -> str:
        """构建最终答案"""
        parts = [f"## 任务完成：{task}\n"]

        # 执行摘要
        completed = sum(1 for s in plan.steps if s.status == "completed")
        failed = sum(1 for s in plan.steps if s.status == "failed")
        parts.append(f"**执行摘要**：共 {len(plan.steps)} 步，完成 {completed} 步" +
                     (f"，失败 {failed} 步" if failed else ""))

        # 详细结果
        parts.append("\n### 详细结果\n")
        for i, result in enumerate(step_results, 1):
            parts.append(f"**Step {i}**: {result}\n")

        return "\n".join(parts)


# ======================== 便捷函数 ========================

def create_agent_graph(settings: Settings | None = None) -> CompiledStateGraph:
    """快捷创建 Agent 图"""
    return AgentGraphBuilder(settings).build()


def create_agent_with_planning(settings: Settings | None = None) -> CompiledStateGraph:
    """快捷创建带 Planning 的 Agent 图"""
    return AgentGraphBuilder(settings).build_with_planning()


def create_plan_based_agent(settings: Settings | None = None) -> PlanBasedAgent:
    """快捷创建 Plan-and-Execute Agent"""
    return PlanBasedAgent(settings)
