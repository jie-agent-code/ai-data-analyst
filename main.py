"""
CLI 交互入口

基于 Rich + prompt_toolkit 的终端 AI Agent 界面。
支持流式 Markdown 输出、命令系统、会话管理。
"""

import asyncio
import logging
import sys
from typing import Optional

from langchain_core.messages import HumanMessage
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from agent.config import get_settings, settings
from agent.core.agent_graph import (
    AgentGraphBuilder,
    PlanBasedAgent,
    create_agent_with_planning,
)
from agent.memory.chat_memory import AgentMemory
from agent.memory.session_store import SessionMeta, SessionStore

# ======================== 日志配置 ========================

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# 降低第三方库日志噪音
for lib in ("httpx", "httpcore", "openai", "anthropic"):
    logging.getLogger(lib).setLevel(logging.WARNING)

logger = logging.getLogger("agent.cli")

# ======================== 全局变量 ========================

console = Console(force_terminal=False)
prompt_style = Style.from_dict({
    "prompt": "bold cyan",
    "separator": "#666666",
})

# 会话状态
_current_session_id: Optional[str] = None
_memory: Optional[AgentMemory] = None
_agent_graph = None
_session_store: Optional[SessionStore] = None
_plan_agent: Optional[PlanBasedAgent] = None
_plan_mode: bool = False  # 是否处于 Plan-and-Execute 模式

# 存储路径用于 prompt_toolkit 历史
_HISTORY_FILE = ".agent_history"


# ======================== 命令处理 ========================

COMMANDS = {
    "/help": "显示帮助信息",
    "/new": "创建新会话",
    "/history": "查看历史会话列表",
    "/load <id>": "加载指定会话",
    "/model <name>": "切换模型 (openai/anthropic/ollama/deepseek/siliconflow)",
    "/tools": "列出可用工具",
    "/plan": "切换 Plan-and-Execute 模式",
    "/clear": "清空当前会话记忆",
    "/exit": "退出程序",
    "/quit": "退出程序",
}


def show_help() -> None:
    """显示帮助信息"""
    table = Table(title="可用命令", border_style="cyan")
    table.add_column("命令", style="bold yellow", width=20)
    table.add_column("说明", style="white")

    for cmd, desc in COMMANDS.items():
        table.add_row(cmd, desc)

    console.print(table)


def show_welcome() -> None:
    """显示欢迎界面"""
    mode_hint = "[yellow]Plan-and-Execute[/yellow]" if _plan_mode else "直接执行"
    console.print()
    console.print(
        Panel.fit(
            "[bold cyan]Python AI Agent[/bold cyan]\n"
            f"[dim]模型: {settings.llm_provider} / {_get_model_name()} | 模式: {mode_hint}[/dim]\n"
            "输入 [yellow]/help[/yellow] 查看命令 · [yellow]/plan[/yellow] 切换模式 · [yellow]/exit[/yellow] 退出",
            border_style="cyan",
            title="Agent 欢迎",
        )
    )
    console.print()


def _get_model_name() -> str:
    """获取当前模型名称"""
    p = settings.llm_provider
    if p == "deepseek":
        return settings.deepseek_model_name
    elif p == "siliconflow":
        return settings.siliconflow_model_name
    elif p == "openai":
        return settings.openai_model_name
    elif p == "anthropic":
        return settings.anthropic_model_name
    return settings.ollama_model_name


async def cmd_new_session() -> None:
    """创建新会话"""
    global _current_session_id, _memory
    _current_session_id = _session_store.create_session(
        title="新会话",
        model_name=_get_model_name(),
    )
    _memory = AgentMemory()
    console.print(f"[green][OK] 已创建新会话: {_current_session_id}[/green]")


async def cmd_history() -> None:
    """显示历史会话"""
    sessions = _session_store.list_sessions()
    if not sessions:
        console.print("[dim]暂无历史会话[/dim]")
        return

    table = Table(title="历史会话", border_style="cyan")
    table.add_column("ID", style="yellow", width=14)
    table.add_column("标题", style="white")
    table.add_column("消息数", width=8)
    table.add_column("更新时间", style="dim", width=20)

    current_mark = " [cyan]<- 当前[/cyan]" if _current_session_id else ""

    for s in sessions:
        title = s.title
        if s.session_id == _current_session_id:
            title += current_mark
        table.add_row(
            s.session_id,
            title[:30],
            str(s.message_count),
            s.updated_at[:19],
        )

    console.print(table)


async def cmd_load_session(session_id: str) -> None:
    """加载指定会话"""
    global _current_session_id, _memory
    meta = _session_store.get_session_meta(session_id)
    if not meta:
        console.print(f"[red][ERR] 会话不存在: {session_id}[/red]")
        return

    loaded = _session_store.load_memory(session_id)
    if loaded:
        _memory = loaded
        _current_session_id = session_id
        console.print(
            f"[green][OK] 已加载会话: {meta.title} "
            f"({_memory.message_count} 条消息)[/green]"
        )
    else:
        # 会话无数据文件，重置
        _current_session_id = session_id
        _memory = AgentMemory()
        console.print(f"[yellow] 会话数据为空，已重置: {session_id}[/yellow]")


async def cmd_switch_model(provider: str) -> None:
    """切换模型"""
    global _agent_graph, _plan_agent
    valid = {"openai", "anthropic", "ollama", "deepseek", "siliconflow"}
    if provider not in valid:
        console.print(f"[red][ERR] 不支持的模型: {provider}，可选: {valid}[/red]")
        return

    settings.llm_provider = provider  # type: ignore
    try:
        _agent_graph = create_agent_with_planning(settings)
        _plan_agent = PlanBasedAgent(settings)
        console.print(
            f"[green][OK] 已切换到 {provider}: {_get_model_name()}[/green]"
        )
    except ValueError as e:
        console.print(f"[red][ERR] 切换失败: {e}[/red]")


def cmd_show_tools() -> None:
    """显示可用工具"""
    from agent.tools import ALL_TOOLS

    table = Table(title="可用工具", border_style="cyan")
    table.add_column("工具名", style="bold yellow", width=20)
    table.add_column("描述", style="white")

    for tool in ALL_TOOLS:
        desc = tool.description or ""
        # 取第一行作为简短描述
        short = desc.split("\n")[0][:80]
        table.add_row(tool.name, short)

    console.print(table)


async def cmd_clear_memory() -> None:
    """清空当前会话记忆"""
    if _memory:
        _memory.clear()
        console.print("[yellow][OK] 会话记忆已清空[/yellow]")


def is_command(text: str) -> bool:
    """判断是否为斜杠命令"""
    return text.strip().startswith("/")


async def handle_command(text: str) -> bool:
    """
    处理斜杠命令。

    Returns:
        True 表示应继续运行，False 表示应退出
    """
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        await _on_exit()
        return False

    elif cmd == "/help":
        show_help()

    elif cmd == "/new":
        await cmd_new_session()

    elif cmd == "/history":
        await cmd_history()

    elif cmd == "/load":
        if arg:
            await cmd_load_session(arg)
        else:
            console.print("[yellow]用法: /load <session_id>[/yellow]")

    elif cmd == "/model":
        if arg:
            await cmd_switch_model(arg)
        else:
            p = settings.llm_provider
            console.print(f"当前模型: [cyan]{p}[/cyan] - {_get_model_name()}")
            console.print("用法: /model <openai|anthropic|ollama|deepseek|siliconflow>")

    elif cmd == "/tools":
        cmd_show_tools()

    elif cmd == "/clear":
        await cmd_clear_memory()

    elif cmd == "/plan":
        global _plan_mode
        _plan_mode = not _plan_mode
        if _plan_mode:
            console.print(
                "[yellow][Plan] 已切换到 Plan-and-Execute 模式[/yellow]\n"
                "[dim]复杂任务将被自动拆解为子步骤，逐步执行并汇总结果。"
                "再次输入 /plan 退出此模式。[/dim]"
            )
        else:
            console.print("[dim][Plan] 已退出 Plan-and-Execute 模式，切换回直接执行模式[/dim]")

    else:
        console.print(f"[red]未知命令: {cmd}，输入 /help 查看帮助[/red]")

    return True


# ======================== 流式输出 ========================

def _safe_text(text: str) -> str:
    """移除 GBK 无法编码的字符（emoji 等），避免 Windows 控制台报错"""
    try:
        text.encode("gbk")
        return text
    except UnicodeEncodeError:
        return text.encode("gbk", errors="ignore").decode("gbk")


async def stream_plan_agent_response(user_input: str) -> None:
    """
    Plan-and-Execute 模式：先规划，再逐步执行。

    使用 Rich Live 组件显示规划和执行进度。
    """
    if not _plan_agent:
        console.print("[red][ERR] Plan Agent 未初始化[/red]")
        return

    # 添加用户消息到记忆
    if _memory is not None:
        _memory.add_user_message(user_input)
    _plan_agent.set_memory(_memory)

    thread_id = _current_session_id or "default"

    try:
        # Phase 1: 规划
        console.print("[yellow]正在分析任务并制定计划...[/yellow]")
        plan = await _plan_agent.planner.create_plan(user_input, "")

        # 显示计划
        if len(plan.steps) > 1:
            console.print(Rule("任务计划"))
            console.print(plan.format_display())
            console.print(Rule("开始执行"))
        else:
            console.print("[dim]简单任务，直接执行[/dim]")

        # Phase 2: 执行
        final_answer = await _plan_agent.execute_with_plan(
            task=user_input,
            context="",
            thread_id=thread_id,
        )

        # 显示结果
        console.print(Rule("执行结果"))
        console.print(Markdown(_safe_text(final_answer)))

        # 保存到记忆
        if _memory is not None:
            _memory.add_ai_message(final_answer)

        # 持久化
        if _session_store and _current_session_id and _memory is not None:
            _session_store.save_memory(
                _current_session_id, _memory, _get_model_name()
            )

    except Exception as e:
        logger.exception("Plan Agent 执行出错")
        console.print(f"\n[red][ERR] 执行出错: {e}[/red]")


async def stream_agent_response(user_input: str) -> None:
    """
    流式执行 Agent 并实时渲染输出。

    根据 _plan_mode 路由到 Plan-and-Execute 或直接执行模式。
    """
    # Plan 模式路由
    if _plan_mode and _plan_agent:
        await stream_plan_agent_response(user_input)
        return

    if not _agent_graph:
        console.print("[red][ERR] Agent 未初始化[/red]")
        return

    # 添加用户消息到记忆
    if _memory is not None:
        _memory.add_user_message(user_input)

    # 构建消息列表
    messages = []
    if _memory is not None:
        messages = _memory.get_messages()
    messages.append(HumanMessage(content=user_input))

    config = {"configurable": {"thread_id": _current_session_id or "default"}, "recursion_limit": 50}

    try:
        accumulated = ""
        with Live(
            Panel("", title="Agent", border_style="cyan"),
            console=console,
            refresh_per_second=10,
            transient=False,
        ) as live:
            async for event in _agent_graph.astream(
                {"messages": messages},
                config,
                stream_mode="updates",
            ):
                # 处理 agent 节点输出
                if "agent" in event:
                    msg = event["agent"].get("messages", [])
                    if msg:
                        last = msg[-1]
                        content = getattr(last, "content", "")
                        if content and not getattr(last, "tool_calls", None):
                            accumulated += str(content)
                            md = Markdown(_safe_text(accumulated))
                            live.update(Panel(md, title="Agent", border_style="cyan"))

                # 处理 tools 节点输出
                elif "tools" in event:
                    tool_msgs = event["tools"].get("messages", [])
                    for tm in tool_msgs:
                        tool_name = getattr(tm, "name", "tool")
                        tool_out = str(getattr(tm, "content", ""))[:120]
                        live.console.print(
                            f"  [dim][TOOL] {_safe_text(tool_name)}: {_safe_text(tool_out[:120])}...[/dim]"
                        )

        # 保存 AI 回复到记忆
        if accumulated and _memory is not None:
            _memory.add_ai_message(accumulated)

        # 持久化
        if _session_store and _current_session_id and _memory is not None:
            _session_store.save_memory(
                _current_session_id, _memory, _get_model_name()
            )

    except Exception as e:
        logger.exception("Agent 执行出错")
        console.print(f"\n[red][ERR] 执行出错: {e}[/red]")


# ======================== 初始化与清理 ========================

async def _init_agent() -> None:
    """初始化 Agent 环境"""
    global _session_store, _current_session_id, _memory, _agent_graph, _plan_agent

    console.print("[dim]正在初始化 Agent...[/dim]")

    # 1. 会话存储
    _session_store = SessionStore()

    # 2. 尝试恢复上次会话
    last_id = _session_store.get_last_session_id()
    if last_id:
        _current_session_id = last_id
    else:
        _current_session_id = _session_store.create_session(
            title="新会话",
            model_name=_get_model_name(),
        )

    # 3. 创建 Agent 图
    _agent_graph = create_agent_with_planning(settings)
    _plan_agent = PlanBasedAgent(settings)

    # 4. 恢复或创建记忆
    loaded_memory = _session_store.load_memory(_current_session_id)
    if loaded_memory:
        _memory = loaded_memory
    else:
        _memory = AgentMemory()

    console.print(
        f"[dim][OK] Agent 就绪 · 会话: {_current_session_id} · "
        f"模型: {settings.llm_provider}/{_get_model_name()}[/dim]"
    )


async def _on_exit() -> None:
    """退出前保存状态"""
    if _session_store and _current_session_id and _memory is not None:
        console.print("[dim]正在保存会话...[/dim]")
        _session_store.save_memory(
            _current_session_id, _memory, _get_model_name()
        )
    console.print("[dim]再见！[/dim]")


# ======================== 主循环 ========================

async def main_loop() -> None:
    """主交互循环"""
    await _init_agent()
    show_welcome()

    # prompt_toolkit 会话（带历史记录）
    try:
        session = PromptSession(
            history=FileHistory(_HISTORY_FILE),
            style=prompt_style,
            message=[
                ("class:prompt", "你 > "),
            ],
        )
        use_prompt_toolkit = True
    except Exception:
        use_prompt_toolkit = False
        console.print("[dim]prompt_toolkit 不可用，使用简单输入模式[/dim]")

    while True:
        try:
            if use_prompt_toolkit:
                user_input = await session.prompt_async()
            else:
                user_input = input("你 > ")

            if not user_input.strip():
                continue

            # 命令处理
            if is_command(user_input):
                should_continue = await handle_command(user_input)
                if not should_continue:
                    break
                continue

            # Agent 处理
            console.print()
            await stream_agent_response(user_input)
            console.print()

        except KeyboardInterrupt:
            console.print("\n[yellow]按 Ctrl+C 再次退出，或输入 /exit[/yellow]")
        except EOFError:
            break

    await _on_exit()


def main() -> None:
    """程序入口"""
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断[/yellow]")
    except Exception as e:
        console.print(f"[red]程序异常退出: {e}[/red]")
        logger.exception("Fatal error")
        sys.exit(1)


if __name__ == "__main__":
    main()
