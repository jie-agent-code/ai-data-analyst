"""
Chainlit Web UI — Python AI Agent 的浏览器聊天入口

启动方式：chainlit run ui/app.py
"""
import asyncio
import json
import logging
from typing import Optional

import chainlit as cl
from langchain_core.messages import HumanMessage, AIMessage

from agent.config import get_settings, settings
from agent.core.agent_graph import (
    AgentGraphBuilder,
    PlanBasedAgent,
    create_agent_with_planning,
)
from agent.memory.chat_memory import AgentMemory
from agent.memory.session_store import SessionStore
from agent.memory.history_manager import HistoryManager, get_history_manager


def _estimate_tokens(text: str) -> int:
    """简单 token 估算：中文 ~1.5 字符/token，英文 ~4 字符/token"""
    if not text:
        return 0
    cn = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    en = len(text) - cn
    return max(1, int(en / 4 + cn / 1.5))


# ======================== 日志 ========================
logging.basicConfig(level=logging.WARNING)
for lib in ("httpx", "httpcore", "openai", "anthropic"):
    logging.getLogger(lib).setLevel(logging.WARNING)
logger = logging.getLogger("agent.web")

# ======================== 会话状态 ========================
_session_store: Optional[SessionStore] = None
_current_session_id: Optional[str] = None


def _get_model_name() -> str:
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


# ======================== Chainlit 生命周期 ========================


@cl.on_chat_start
async def on_chat_start():
    """每次新对话/刷新时初始化"""
    global _session_store, _current_session_id

    # 1. 会话存储
    if _session_store is None:
        _session_store = SessionStore()

    # 2. 创建或恢复会话
    last_id = _session_store.get_last_session_id()
    if last_id:
        _current_session_id = last_id
    else:
        _current_session_id = _session_store.create_session(
            title="Web 会话", model_name=_get_model_name()
        )

    # 3. 创建 Agent 图
    agent_graph = create_agent_with_planning(settings)

    # 4. 创建 Plan-and-Execute Agent
    plan_agent = PlanBasedAgent(settings)

    # 5. 恢复或创建记忆
    loaded_memory = _session_store.load_memory(_current_session_id)
    memory = loaded_memory if loaded_memory else AgentMemory()

    # 6. 历史记录管理器
    history_mgr = get_history_manager()
    cl.user_session.set("history_mgr", history_mgr)

    # 7. 存入 Chainlit 会话
    cl.user_session.set("agent_graph", agent_graph)
    cl.user_session.set("plan_agent", plan_agent)
    cl.user_session.set("memory", memory)
    cl.user_session.set("session_id", _current_session_id)
    cl.user_session.set("plan_mode", False)  # 默认非 Plan 模式

    # 8. 扫描 workspace
    ws_info = "工作区中没有数据文件，上传一份 CSV 或 Excel 开始分析吧"
    try:
        from agent.tools.workspace_tools import scan_workspace
        import json as _json
        scan_result = _json.loads(scan_workspace.func())
        data_files = scan_result.get("data_files", [])
        report_files = scan_result.get("report_files", [])

        if data_files:
            names = ", ".join(f"`{f['name']}`" for f in data_files[:5])
            ws_info = f"工作区有 **{len(data_files)}** 个数据文件：{names}"
            if len(data_files) > 5:
                ws_info += f" 等"
            # 智能建议
            if any("sales" in f['name'].lower() for f in data_files):
                ws_info += "\n\n💡 试试说「**分析销售数据**」或「**看下退货率趋势**」"
            elif any("分析" in f['name'] or "report" in f['name'].lower() for f in data_files):
                ws_info += "\n\n💡 试试说「**帮我看下报告**」或「**看看洞察**」"
        if report_files:
            rnames = ", ".join(f"`{f['name']}`" for f in report_files[:3])
            ws_info += f"\n📄 已有 {len(report_files)} 份报告：{rnames}"
    except Exception:
        pass

    # 9. 欢迎消息
    model_label = f"{settings.llm_provider}/{_get_model_name()}"
    existing_msgs = memory.message_count
    greeting = f"你好！我是你的数据分析助手 👋\n\n{ws_info}\n\n**模型**: {model_label}  |  **模式**: 直接执行 (`/规划` 切换)"
    if existing_msgs:
        greeting += f"  \n**本次已有**: {existing_msgs} 条消息"
    greeting += "\n\n命令: `/新对话` `/历史` `/规划`"

    await cl.Message(content=greeting).send()


@cl.on_message
async def on_message(message: cl.Message):
    """处理用户消息，流式输出 Agent 回复"""
    agent_graph = cl.user_session.get("agent_graph")
    memory: AgentMemory = cl.user_session.get("memory")
    session_id = cl.user_session.get("session_id")
    plan_agent: Optional[PlanBasedAgent] = cl.user_session.get("plan_agent")
    plan_mode: bool = cl.user_session.get("plan_mode", False)

    if agent_graph is None:
        await cl.Message(content="Agent 未初始化，请刷新页面").send()
        return

    user_input = message.content.strip()

    # 检查是否为命令
    if user_input.startswith("/"):
        await _handle_command(user_input)
        return

    # Plan-and-Execute 模式路由
    if plan_mode and plan_agent:
        await _stream_plan_response(user_input, plan_agent, memory, session_id)
        return

    # 添加到历史记录
    history_mgr: HistoryManager = cl.user_session.get("history_mgr")
    if history_mgr:
        history_mgr.add_entry(session_id, "user", user_input)

    # 添加用户消息到记忆
    memory.add_user_message(user_input)

    # 构建消息列表
    messages = memory.get_messages()
    messages.append(HumanMessage(content=user_input))

    config = {"configurable": {"thread_id": session_id or "default"}, "recursion_limit": 50}

    # 创建流式消息容器
    msg = cl.Message(content="")

    # 用于收集工具调用信息 + 步骤进度
    tool_calls_log: list[str] = []
    tool_steps: list[dict] = []  # [{"name": ..., "status": "running"|"done"}]

    # 步骤进度消息容器
    plan_msg: cl.Message | None = None

    try:
        accumulated = ""
        async for event in agent_graph.astream_events(
            {"messages": messages}, config, version="v2"
        ):
            kind = event.get("event", "")

            # ---- 工具调用开始 ----
            if kind == "on_tool_start":
                tool_name = event.get("name", "tool")
                tool_input = event.get("data", {}).get("input", {})
                step = cl.Step(name=tool_name, type="tool")
                step.input = str(tool_input)[:500]
                step.output = ""
                await step.send()
                cl.user_session.set(f"step_{event['run_id']}", step)

                # 记录步骤进度
                tool_steps.append({"name": tool_name, "status": "running"})

                # 显示实时进度条
                plan_lines = ["## 📋 执行进度\n"]
                for i, s in enumerate(tool_steps, 1):
                    icon = "✅" if s["status"] == "done" else "🔄"
                    plan_lines.append(f"{icon} Step {i}: `{s['name']}`")
                if plan_msg is None:
                    plan_msg = cl.Message(content="\n".join(plan_lines))
                    await plan_msg.send()
                else:
                    plan_msg.content = "\n".join(plan_lines)
                    await plan_msg.update()

            # ---- 工具调用结束 ----
            elif kind == "on_tool_end":
                step = cl.user_session.get(f"step_{event['run_id']}")
                if step:
                    output = str(event.get("data", {}).get("output", ""))
                    step.output = output[:1000]
                    await step.update()
                    tool_calls_log.append(f"🔧 `{step.name}` 完成")

                    # 更新步骤进度
                    for s in tool_steps:
                        if s["status"] == "running":
                            s["status"] = "done"
                            break
                    if plan_msg:
                        plan_lines = ["## 📋 执行进度\n"]
                        for i, s in enumerate(tool_steps, 1):
                            icon = "✅" if s["status"] == "done" else "🔄"
                            plan_lines.append(f"{icon} Step {i}: `{s['name']}`")
                        plan_msg.content = "\n".join(plan_lines)
                        await plan_msg.update()

                    # 图表工具：复制图片到 Chainlit public 目录并内嵌显示
                    if step.name in ("create_bar_chart", "create_pie_chart", "create_line_chart"):
                        import re, shutil
                        from pathlib import Path as _Path
                        match = re.search(r"文件路径:\s*(.+)", output)
                        if match:
                            src = _Path(match.group(1).strip())
                            if src.exists():
                                # 复制到 .chainlit/public/ 使 Chainlit 可访问
                                pub_dir = _Path(".chainlit/public")
                                pub_dir.mkdir(parents=True, exist_ok=True)
                                dest = pub_dir / src.name
                                shutil.copy2(src, dest)
                                try:
                                    await cl.Message(
                                        content="📊 图表已生成",
                                        elements=[cl.Image(name="图表", path=src.name, size="large")],
                                    ).send()
                                except Exception:
                                    pass

            # ---- LLM 流式输出 ----
            elif kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    # 过滤 tool_calls 的 chunk（json 部分）
                    if not isinstance(chunk, dict) and not getattr(chunk, "tool_calls", None):
                        accumulated += str(chunk.content)
                        # 每积累一定量更新一次，减少渲染压力
                        if len(accumulated) % 10 == 0:
                            msg.content = accumulated
                            await msg.send()

        # 最终更新
        if accumulated:
            # 估算 token 消耗
            total_input = len(user_input) + sum(len(str(m.content)) for m in messages if hasattr(m, 'content'))
            input_tokens = _estimate_tokens(str(total_input))
            output_tokens = _estimate_tokens(accumulated)
            accumulated += f"\n\n---\n💬 预估消耗: 输入 ~{input_tokens} tokens + 输出 ~{output_tokens} tokens"

            msg.content = accumulated
            await msg.send()
            # 保存 AI 回复（不含 token 标注）
            memory.add_ai_message(accumulated)

            # 完成进度条
            if plan_msg and tool_steps:
                plan_lines = ["## 📋 执行进度\n"]
                for i, s in enumerate(tool_steps, 1):
                    plan_lines.append(f"✅ Step {i}: `{s['name']}`")
                plan_lines.append("\n✅ 全部完成")
                plan_msg.content = "\n".join(plan_lines)
                await plan_msg.update()

            # 保存到历史
            if history_mgr:
                history_mgr.add_entry(session_id, "assistant", accumulated)
        elif tool_calls_log:
            msg.content = "\n".join(tool_calls_log)
            await msg.send()
        else:
            msg.content = "（Agent 未返回有效响应）"
            await msg.send()

    except Exception as e:
        logger.exception("Agent 执行出错")
        msg.content = f"❌ 执行出错: {e}"
        await msg.send()

    # 持久化
    if _session_store and _current_session_id:
        _session_store.save_memory(_current_session_id, memory, _get_model_name())


# ======================== 设置面板 ========================

@cl.set_starters
async def set_starters():
    """设置建议问题"""
    return [
        cl.Starter(
            label="搜索验证 (亮点)",
            message="帮我搜索最近的 AI 大新闻，用多个来源交叉验证，标注可信度",
            icon="/public/writer.svg",
        ),
        cl.Starter(
            label="文件操作",
            message="在 workspace 目录下创建一个 Python 学习路线.md，列出 5 个阶段和每个阶段的关键技能",
            icon="/public/writer.svg",
        ),
        cl.Starter(
            label="代码执行",
            message="用 Python 计算 1 到 1000 之间的所有完数（perfect number），并解释什么是完数",
            icon="/public/writer.svg",
        ),
        cl.Starter(
            label="任务规划",
            message="帮我研究并规划一个 Flask REST API 项目的目录结构：先搜索最佳实践，然后生成项目骨架文件",
            icon="/public/writer.svg",
        ),
    ]


# ======================== 命令处理 ========================


async def _stream_plan_response(
    user_input: str,
    plan_agent: PlanBasedAgent,
    memory: AgentMemory,
    session_id: str,
) -> None:
    """Plan-and-Execute 模式：先规划再逐步执行，实时显示进度"""
    thinking_msg = cl.Message(content="🔍 正在分析任务并制定计划...")
    await thinking_msg.send()

    # Phase 1: 规划
    try:
        plan_agent.set_memory(memory)
        plan = await plan_agent.planner.create_plan(user_input, "")

        # 显示计划
        if len(plan.steps) > 1:
            plan_lines = ["## 📋 任务计划\n"]
            for step in plan.steps:
                plan_lines.append(
                    f"**Step {step.step}**: {step.description}\n"
                    f"  └ 工具: `{step.tool}` | 预期产出: {step.expected_output}"
                )
            thinking_msg.content = "\n".join(plan_lines)
        else:
            thinking_msg.content = "（简单任务，直接执行）"
        await thinking_msg.update()

        # Phase 2: 执行每一步并显示进度
        result_msg = cl.Message(content="")
        accumulated_results: list[str] = []

        for step_idx, step in enumerate(plan.steps):
            step_cl = cl.Step(
                name=f"Step {step.step}",
                type="tool",
                show_input=True,
            )
            step_cl.input = f"**{step.description}**\n工具: `{step.tool}`"
            await step_cl.send()

            step.mark_running()
            exec_context = plan.get_execution_context()
            step_prompt = (
                f"请完成以下子任务：\n\n{step.description}\n\n"
                f"预期产出：{step.expected_output}\n\n{exec_context}"
            )

            config = {
                "configurable": {"thread_id": f"{session_id}_step_{step_idx}"},
                "recursion_limit": 50,
            }

            try:
                messages = [HumanMessage(content=step_prompt)]
                step_output = ""
                async for event in plan_agent.agent_graph.astream(
                    {"messages": messages}, config, stream_mode="updates"
                ):
                    if "agent" in event:
                        msgs = event["agent"].get("messages", [])
                        if msgs:
                            content = getattr(msgs[-1], "content", "")
                            if content and not getattr(msgs[-1], "tool_calls", None):
                                step_output += str(content)

                step.mark_completed(step_output)
                step_cl.output = step_output[:1000] or "（已完成）"
                accumulated_results.append(f"**Step {step.step}**: {step_output[:500]}")
            except Exception as e:
                step.mark_failed(str(e))
                step_cl.output = f"❌ 失败: {e}"
                accumulated_results.append(f"**Step {step.step}** ❌ 失败: {e}")

            await step_cl.update()

        # Phase 3: 汇总
        result_content = "\n\n---\n\n".join(accumulated_results) or "执行完成"
        result_msg.content = result_content
        await result_msg.send()

        # 保存
        memory.add_user_message(user_input)
        memory.add_ai_message(result_content)

    except Exception as e:
        logger.exception("Plan Agent 执行出错")
        await cl.Message(content=f"❌ 执行出错: {e}").send()

    # 持久化
    if _session_store and _current_session_id:
        _session_store.save_memory(_current_session_id, memory, _get_model_name())





async def _handle_command(text: str):
    """处理斜杠命令"""
    global _current_session_id

    session_id = cl.user_session.get("session_id", "")
    history_mgr: HistoryManager | None = cl.user_session.get("history_mgr")
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd == "/new" or cmd == "/新对话":
        # 1. 持久化当前会话
        if _session_store and _current_session_id:
            memory: AgentMemory = cl.user_session.get("memory")
            if memory:
                _session_store.save_memory(_current_session_id, memory, _get_model_name())
            old_id = _current_session_id

        # 2. 创建新会话
        _current_session_id = _session_store.create_session(
            title="新会话", model_name=_get_model_name()
        )

        # 3. 重置记忆和 Agent
        new_memory = AgentMemory()
        new_graph = create_agent_with_planning(settings)
        cl.user_session.set("memory", new_memory)
        cl.user_session.set("agent_graph", new_graph)
        cl.user_session.set("session_id", _current_session_id)

        # 4. 告诉用户
        msg = f"## 🆕 新对话已开启\n\n会话: `{_current_session_id}`\n旧对话已存为历史记录"
        if history_mgr:
            count = len(history_mgr.list_conversations())
            msg += f"\n共 {count} 条历史记录 (输入 `/历史` 查看)"
        await cl.Message(content=msg).send()

    elif cmd == "/历史" or cmd == "/history":
        if not history_mgr:
            await cl.Message(content="历史管理器未初始化").send()
            return
        conversations = history_mgr.list_conversations()
        if not conversations:
            await cl.Message(content="📭 暂无历史记录").send()
            return

        lines = ["## 📋 历史对话记录\n"]
        for i, c in enumerate(conversations[:20], 1):
            msg_count = len(c.messages)
            date = c.updated_at[:10] if c.updated_at else c.created_at[:10]
            lines.append(
                f"{i}. **{c.title}** — {msg_count} 条消息 ({date})\n"
                f"   `{c.session_id}`"
            )
        lines.append(
            "\n---\n输入 `/加载 <编号>` 或 `/查看 <编号>` 查看完整对话内容"
        )
        await cl.Message(content="\n".join(lines)).send()

    elif cmd == "/加载" or cmd == "/查看":
        if not history_mgr:
            await cl.Message(content="历史管理器未初始化").send()
            return
        conversations = history_mgr.list_conversations()
        if not conversations:
            await cl.Message(content="暂无历史记录").send()
            return

        try:
            idx = int(arg) - 1
            if 0 <= idx < len(conversations):
                conv = conversations[idx]
                preview = history_mgr.get_formatted_preview(conv.session_id)
                await cl.Message(content=preview[:5000]).send()
            else:
                await cl.Message(content=f"编号超出范围，共 {len(conversations)} 条记录").send()
        except ValueError:
            await cl.Message(content="请提供有效编号，例如 `/加载 1`").send()

    elif cmd == "/删除":
        if not history_mgr or not arg:
            await cl.Message(content="用法: `/删除 <编号>`").send()
            return
        conversations = history_mgr.list_conversations()
        try:
            idx = int(arg) - 1
            if 0 <= idx < len(conversations):
                sid = conversations[idx].session_id
                history_mgr.delete_conversation(sid)
                await cl.Message(content=f"已删除: {conversations[idx].title}").send()
            else:
                await cl.Message(content=f"编号超出范围").send()
        except ValueError:
            await cl.Message(content="请提供有效编号").send()

    elif cmd == "/规划" or cmd == "/plan":
        current_mode = cl.user_session.get("plan_mode", False)
        new_mode = not current_mode
        cl.user_session.set("plan_mode", new_mode)
        if new_mode:
            await cl.Message(
                content="## 🧠 已切换到 Plan-and-Execute 模式\n\n"
                "复杂任务将被自动拆解为子步骤，逐步执行并汇总结果。\n"
                "输入 `/规划` 可随时退出。"
            ).send()
        else:
            await cl.Message(
                content="## 🔄 已切换回直接执行模式\n\n"
                "Agent 将在单轮对话中直接完成任务。"
            ).send()

    else:
        await cl.Message(content=f"未知命令: {cmd}\n\n可用命令: `/新对话`, `/历史`, `/加载 <编号>`, `/删除 <编号>`, `/规划`").send()


@cl.on_chat_resume
async def on_chat_resume(thread: dict):
    """恢复历史会话"""
    global _current_session_id

    thread_id = thread.get("id", "")
    if thread_id and _session_store:
        meta = _session_store.get_session_meta(thread_id)
        if meta:
            _current_session_id = thread_id
            loaded = _session_store.load_memory(thread_id)
            if loaded:
                cl.user_session.set("memory", loaded)

        # 重新创建 agent
        agent_graph = create_agent_with_planning(settings)
        cl.user_session.set("agent_graph", agent_graph)
