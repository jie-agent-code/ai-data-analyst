"""
记忆管理器

基于 LangChain InMemoryChatMessageHistory 的对话记忆管理。
实现滑动窗口 + 自动摘要策略，防止 token 溢出同时保留关键上下文。
"""

import logging
from typing import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)

from agent.config import get_settings

logger = logging.getLogger(__name__)

# 摘要生成的系统提示
_SUMMARY_PROMPT = """请用 2-3 句话总结以下对话的关键内容，保留重要的事实、决策和结论。

对话内容：
{messages}

摘要："""


class AgentMemory:
    """Agent 对话记忆管理器

    策略：
    - 短期记忆：滑动窗口保留最近 N 条消息（token 数不超 max_tokens）
    - 触发条件：当前总 token 超过 threshold 时，对早期消息生成摘要
    - 长期记忆：摘要作为 SystemMessage 注入上下文前缀
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        max_tokens: int | None = None,
        summary_threshold: int | None = None,
    ):
        settings = get_settings()

        self.max_tokens = max_tokens or settings.memory_max_tokens
        self.summary_threshold = summary_threshold or settings.memory_summary_threshold
        self.llm = llm  # 用于生成摘要（可选，仅在需要摘要时）

        # 内部消息列表（系统提示 + 摘要 + 历史 + 当前对话）
        self._system_messages: list[SystemMessage] = []
        self._summary: str = ""
        self._messages: list[BaseMessage] = []

    # ======================== 消息管理 ========================

    def set_system_prompt(self, prompt: str) -> None:
        """设置系统提示词"""
        self._system_messages = [SystemMessage(content=prompt)]

    def add_user_message(self, content: str) -> None:
        """添加用户消息"""
        self._messages.append(HumanMessage(content=content))

    def add_ai_message(self, content: str) -> None:
        """添加 AI 回复消息"""
        self._messages.append(AIMessage(content=content))

    def add_tool_message(self, content: str, tool_call_id: str) -> None:
        """添加工具调用结果消息"""
        self._messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))

    def add_message(self, message: BaseMessage) -> None:
        """添加任意类型的消息"""
        self._messages.append(message)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """批量添加消息"""
        self._messages.extend(messages)

    # ======================== 上下文构建 ========================

    def get_messages(self) -> list[BaseMessage]:
        """
        获取完整的消息上下文（用于发送给 LLM）

        拼接顺序：系统提示 → 摘要（如有）→ 历史消息
        """
        self._maybe_trim_and_summarize()

        result: list[BaseMessage] = list(self._system_messages)
        if self._summary:
            result.append(
                SystemMessage(content=f"[对话历史摘要]\n{self._summary}")
            )
        result.extend(self._messages)
        return result

    def get_recent_messages(self, n: int = 10) -> list[BaseMessage]:
        """获取最近 n 条消息（不含系统和摘要）"""
        return self._messages[-n:]

    # ======================== Token 管理 ========================

    def count_tokens(self, messages: list[BaseMessage] | None = None) -> int:
        """估算消息列表的 token 数量"""
        msgs = messages or self._messages
        return _estimate_tokens(msgs)

    def _maybe_trim_and_summarize(self) -> None:
        """检查是否需要裁剪和生成摘要"""
        if not self._messages:
            return

        token_count = self.count_tokens()

        # 未超过阈值，无需处理
        if token_count <= self.max_tokens:
            return

        # 超过阈值：裁剪最早的消息
        # 保留最近的消息，对裁剪部分生成摘要
        logger.info(
            "Token 溢出: %d > %d, 触发裁剪与摘要",
            token_count,
            self.max_tokens,
        )

        # 使用 LangChain trim_messages 保留最近的消息
        kept = trim_messages(
            self._messages,
            max_tokens=self.max_tokens,
            strategy="last",  # 保留最后的
            token_counter=_estimate_tokens,
            include_system=False,
            allow_partial=False,
            start_on="human",  # 从 HumanMessage 开始
        )

        # 被裁剪掉的消息
        trimmed = self._messages[: -len(kept)] if kept else self._messages[:]

        # 生成新摘要
        if trimmed and self.llm:
            self._summary = self._generate_summary(trimmed + ([self._summary] if self._summary else []))

        # 更新消息列表
        self._messages = self._messages[-len(kept):] if kept else self._messages

    # ======================== 摘要生成 ========================

    def _generate_summary(self, messages: list[BaseMessage]) -> str:
        """调用 LLM 生成对话摘要"""
        if not self.llm:
            return self._summary or ""

        try:
            # 构建摘要用的消息文本
            msg_texts = []
            for m in messages:
                role = m.__class__.__name__
                content = getattr(m, "content", "")
                if isinstance(content, str) and content.strip():
                    msg_texts.append(f"[{role}] {content[:200]}")

            text = "\n".join(msg_texts)
            if not text.strip():
                return self._summary or ""

            prompt = _SUMMARY_PROMPT.format(messages=text)

            # 同步调用（摘要不需要流式）
            from langchain_core.messages import HumanMessage as HM

            response = self.llm.invoke([HM(content=prompt)])
            summary = str(response.content).strip()

            # 合并旧摘要
            if self._summary:
                summary = f"{self._summary}\n{summary}"

            logger.info("生成对话摘要: %s...", summary[:100])
            return summary

        except Exception as e:
            logger.warning("生成摘要失败: %s", e)
            return self._summary or ""

    # ======================== 序列化 ========================

    def to_dict(self) -> dict:
        """序列化为字典（用于持久化）"""
        return {
            "summary": self._summary,
            "system_messages": [
                {"role": "system", "content": m.content}
                for m in self._system_messages
            ],
            "messages": [
                {
                    "role": m.__class__.__name__,
                    "content": m.content,
                    "tool_call_id": getattr(m, "tool_call_id", None),
                    "tool_calls": getattr(m, "tool_calls", None),
                }
                for m in self._messages
            ],
        }

    @classmethod
    def from_dict(cls, data: dict, llm: BaseChatModel | None = None) -> "AgentMemory":
        """从字典恢复"""
        memory = cls(llm=llm)

        memory._summary = data.get("summary", "")

        for sm in data.get("system_messages", []):
            memory._system_messages.append(SystemMessage(content=sm["content"]))

        role_map = {
            "HumanMessage": HumanMessage,
            "AIMessage": AIMessage,
            "ToolMessage": ToolMessage,
            "SystemMessage": SystemMessage,
        }
        for m in data.get("messages", []):
            cls_ = role_map.get(m["role"], AIMessage)
            kwargs = {"content": m.get("content", "")}
            if m["role"] == "ToolMessage" and m.get("tool_call_id"):
                kwargs["tool_call_id"] = m["tool_call_id"]
            if m["role"] == "AIMessage" and m.get("tool_calls"):
                kwargs["tool_calls"] = m["tool_calls"]
            memory._messages.append(cls_(**kwargs))

        return memory

    def clear(self) -> None:
        """清空所有记忆"""
        self._messages = []
        self._summary = ""
        logger.info("记忆已清空")

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def message_count(self) -> int:
        return len(self._messages)


def _estimate_tokens(messages: list[BaseMessage]) -> int:
    """
    估算消息列表的 token 数量。

    优先使用 tiktoken，不可用时使用字符数 / 4 的粗略估算。
    """
    total_text = ""
    for m in messages:
        content = getattr(m, "content", "")
        if isinstance(content, str):
            total_text += content + " "
        elif isinstance(content, list):
            # 多模态内容列表
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    total_text += part["text"] + " "

    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(total_text))
    except (ImportError, Exception):
        # 粗略估算：英文 1 token ≈ 4 字符，中文 1 token ≈ 1.5 字符
        # 取折中值 3
        return len(total_text) // 3
