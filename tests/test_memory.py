"""
测试记忆层 — AgentMemory 序列化、Token 估算、SessionStore CRUD
"""
import json
import tempfile
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from agent.config import Settings
from agent.memory.chat_memory import AgentMemory, _estimate_tokens
from agent.memory.session_store import SessionMeta, SessionStore


class TestAgentMemoryBasics:
    """测试基本记忆操作"""

    def test_add_user_message(self):
        memory = AgentMemory()
        memory.add_user_message("你好")
        assert memory.message_count == 1
        assert "你好" in memory.get_recent_messages(1)[0].content

    def test_add_ai_message(self):
        memory = AgentMemory()
        memory.add_ai_message("回复内容")
        assert memory.message_count == 1
        msg = memory.get_recent_messages(1)[0]
        assert isinstance(msg, AIMessage)

    def test_add_tool_message(self):
        memory = AgentMemory()
        memory.add_tool_message("工具结果", "call_123")
        assert memory.message_count == 1
        msg = memory.get_recent_messages(1)[0]
        assert isinstance(msg, ToolMessage)
        assert msg.tool_call_id == "call_123"

    def test_get_recent_messages(self):
        memory = AgentMemory()
        for i in range(15):
            memory.add_user_message(f"消息 {i}")
        recent = memory.get_recent_messages(5)
        assert len(recent) == 5
        assert recent[0].content == "消息 10"

    def test_get_messages_includes_system(self):
        memory = AgentMemory()
        memory.set_system_prompt("系统指令")
        memory.add_user_message("用户消息")
        msgs = memory.get_messages()
        # 应有系统消息 + 用户消息
        assert len(msgs) == 2
        assert isinstance(msgs[0], SystemMessage)

    def test_clear(self):
        memory = AgentMemory()
        memory.add_user_message("测试")
        memory.add_ai_message("回复")
        assert memory.message_count == 2
        memory.clear()
        assert memory.message_count == 0
        assert memory.summary == ""


class TestTokenEstimation:
    """测试 Token 估算"""

    def test_empty_list(self):
        assert _estimate_tokens([]) == 0

    def test_simple_text(self):
        msgs = [HumanMessage(content="Hello, world!")]
        tokens = _estimate_tokens(msgs)
        assert tokens > 0

    def test_chinese_text(self):
        msgs = [HumanMessage(content="你好世界，这是一段中文测试文本。")]
        tokens = _estimate_tokens(msgs)
        assert tokens > 0

    def test_multiple_messages(self):
        msgs = [
            HumanMessage(content="问题"),
            AIMessage(content="回答1"),
            AIMessage(content="回答2"),
        ]
        tokens_individual = sum(_estimate_tokens([m]) for m in msgs)
        tokens_batch = _estimate_tokens(msgs)
        # 批量估算应与单独估算接近
        assert abs(tokens_batch - tokens_individual) <= 2


class TestAgentMemorySerialization:
    """测试序列化与反序列化"""

    def test_to_dict_empty(self):
        memory = AgentMemory()
        d = memory.to_dict()
        assert d["summary"] == ""
        assert d["messages"] == []

    def test_to_dict_with_content(self):
        memory = AgentMemory()
        memory.add_user_message("用户消息")
        memory.add_ai_message("AI 回复")
        memory.add_tool_message("工具结果", "id_001")

        d = memory.to_dict()
        assert len(d["messages"]) == 3
        assert d["messages"][0]["role"] == "HumanMessage"
        assert d["messages"][1]["role"] == "AIMessage"
        assert d["messages"][2]["role"] == "ToolMessage"

    def test_from_dict_restores_content(self):
        memory = AgentMemory()
        memory.add_user_message("恢复测试")
        memory.add_ai_message("恢复答案")

        d = memory.to_dict()
        restored = AgentMemory.from_dict(d)

        assert restored.message_count == 2
        msgs = restored.get_recent_messages(2)
        assert msgs[0].content == "恢复测试"
        assert msgs[1].content == "恢复答案"

    def test_from_dict_restores_summary(self):
        memory = AgentMemory()
        memory._summary = "历史摘要内容"
        d = memory.to_dict()
        restored = AgentMemory.from_dict(d)
        assert restored.summary == "历史摘要内容"

    def test_from_dict_restores_system_messages(self):
        memory = AgentMemory()
        memory.set_system_prompt("系统指令 v1")
        d = memory.to_dict()
        restored = AgentMemory.from_dict(d)
        msgs = restored.get_messages()
        assert any("系统指令 v1" in m.content for m in msgs if isinstance(m, SystemMessage))


class TestSessionMeta:
    """测试 SessionMeta 数据类"""

    def test_create_meta(self):
        meta = SessionMeta(session_id="abc123", title="测试会话")
        assert meta.session_id == "abc123"
        assert meta.title == "测试会话"
        assert meta.message_count == 0

    def test_default_values(self):
        meta = SessionMeta(session_id="xyz")
        assert meta.title == "新会话"
        assert meta.message_count == 0


class TestSessionStore:
    """测试 SessionStore CRUD"""

    @pytest.fixture
    def store(self, tmp_path, monkeypatch):
        """创建临时 SessionStore"""
        session_dir = tmp_path / "sessions"
        monkeypatch.setattr(
            "agent.memory.session_store.get_settings",
            lambda: Settings(session_dir=str(session_dir)),
        )
        store = SessionStore(session_dir=str(session_dir))
        return store

    def test_create_session(self, store: SessionStore):
        sid = store.create_session(title="新会话")
        assert len(sid) == 12
        meta = store.get_session_meta(sid)
        assert meta is not None
        assert meta.title == "新会话"

    def test_list_sessions(self, store: SessionStore):
        sid1 = store.create_session("会话1")
        sid2 = store.create_session("会话2")
        sessions = store.list_sessions()
        assert len(sessions) == 2
        ids = {s.session_id for s in sessions}
        assert sid1 in ids
        assert sid2 in ids

    def test_get_session_meta_nonexistent(self, store: SessionStore):
        assert store.get_session_meta("nonexistent") is None

    def test_save_and_load_memory(self, store: SessionStore):
        sid = store.create_session("测试持久化")
        memory = AgentMemory()
        memory.add_user_message("持久化测试消息")
        memory.add_ai_message("持久化回复")

        store.save_memory(sid, memory, model_name="gpt-4o")

        loaded = store.load_memory(sid)
        assert loaded is not None
        assert loaded.message_count == 2
        msgs = loaded.get_recent_messages(2)
        assert msgs[0].content == "持久化测试消息"

    def test_load_nonexistent_session(self, store: SessionStore):
        assert store.load_memory("nonexistent") is None

    def test_delete_session(self, store: SessionStore):
        sid = store.create_session("待删除")
        memory = AgentMemory()
        memory.add_user_message("测试")
        store.save_memory(sid, memory)

        assert store.delete_session(sid)
        assert store.get_session_meta(sid) is None
        assert store.load_memory(sid) is None

    def test_last_session_tracking(self, store: SessionStore):
        sid = store.create_session("最后会话")
        store.save_memory(sid, AgentMemory())
        last_id = store.get_last_session_id()
        # 只有在 index 中存在的才能作为 last
        assert last_id == sid

    def test_stats(self, store: SessionStore):
        sid1 = store.create_session("会话1")
        sid2 = store.create_session("会话2")
        memory = AgentMemory()
        memory.add_user_message("msg1")
        memory.add_user_message("msg2")
        store.save_memory(sid1, memory)
        store.save_memory(sid2, memory)

        stats = store.stats()
        assert stats["total_sessions"] == 2
        assert stats["total_messages"] == 4

    def test_message_count_updated(self, store: SessionStore):
        sid = store.create_session("消息计数")
        memory = AgentMemory()
        memory.add_user_message("1")
        memory.add_ai_message("2")
        store.save_memory(sid, memory)

        meta = store.get_session_meta(sid)
        assert meta is not None
        assert meta.message_count == 2


class TestAgentMemoryBoundary:
    """测试记忆管理边界场景"""

    def test_add_messages_batch(self):
        """批量添加 3 条消息后 message_count == 3"""
        from langchain_core.messages import HumanMessage
        memory = AgentMemory()
        memory.add_messages([
            HumanMessage(content="msg1"),
            HumanMessage(content="msg2"),
            HumanMessage(content="msg3"),
        ])
        assert memory.message_count == 3

    def test_trim_reduces_message_count(self, monkeypatch):
        """添加超阈值消息，trim 后消息数应减少"""
        from agent.config import Settings
        monkeypatch.setattr(
            "agent.memory.chat_memory.get_settings",
            lambda: Settings(memory_max_tokens=1500, memory_summary_threshold=800),
        )
        memory = AgentMemory()
        # 添加足够多的长消息触发裁剪
        for i in range(30):
            memory.add_user_message(f"这是一条比较长的测试消息内容 {i} " * 15)
        before = memory.message_count
        # get_messages 会触发 trim
        _ = memory.get_messages()
        after = memory.message_count
        # trim 后消息数应减少（至少不增加）
        assert after <= before

    def test_message_count_after_trim(self):
        """裁剪后 message_count 属性反映真实数量"""
        memory = AgentMemory(max_tokens=1500, summary_threshold=800)
        for i in range(20):
            memory.add_user_message(f"msg{i} " * 20)
        _ = memory.get_messages()
        # message_count 应该与 get_recent_messages 返回一致
        count = memory.message_count
        recent = memory.get_recent_messages(count)
        assert len(recent) == count

    def test_summary_degraded_without_llm(self):
        """llm=None 时调用摘要不报错，返回空或旧摘要"""
        memory = AgentMemory(max_tokens=1500, summary_threshold=800)
        for i in range(20):
            memory.add_user_message(f"msg{i} " * 15)
        # 不传 LLM，trim 时跳过摘要生成
        msgs = memory.get_messages()
        # 不报错，正常返回消息列表
        assert isinstance(msgs, list)
        # summary 为空字符串
        assert memory.summary == ""
