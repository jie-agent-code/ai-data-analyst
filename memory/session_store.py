"""
会话持久化存储

将 AgentMemory 序列化为 JSON 文件，支持会话的创建、列出、加载、删除。
启动时自动恢复上次会话，退出时自动保存。
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from agent.config import get_settings
from agent.memory.chat_memory import AgentMemory

logger = logging.getLogger(__name__)


class SessionMeta(BaseModel):
    """会话元数据"""
    session_id: str
    title: str = "新会话"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    message_count: int = 0
    model_name: str = ""


class SessionStore:
    """会话持久化存储

    目录结构：
        sessions/
        ├── index.json            # 会话索引
        ├── {session_id}.json     # 会话数据文件
        └── last_session.txt      # 上次会话 ID
    """

    def __init__(self, session_dir: str | None = None):
        settings = get_settings()
        self._dir = Path(session_dir or settings.session_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.json"
        self._last_session_path = self._dir / "last_session.txt"
        self._index: dict[str, SessionMeta] = {}
        self._load_index()

    # ======================== 索引管理 ========================

    def _load_index(self) -> None:
        """加载会话索引"""
        if self._index_path.exists():
            try:
                data = json.loads(self._index_path.read_text(encoding="utf-8"))
                self._index = {
                    sid: SessionMeta(**meta)
                    for sid, meta in data.items()
                }
                logger.info("加载会话索引: %d 个会话", len(self._index))
            except Exception as e:
                logger.warning("加载会话索引失败: %s", e)
                self._index = {}

    def _save_index(self) -> None:
        """保存会话索引"""
        try:
            data = {sid: meta.model_dump() for sid, meta in self._index.items()}
            self._index_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.error("保存会话索引失败: %s", e)

    # ======================== 会话 CRUD ========================

    def create_session(
        self,
        title: str = "新会话",
        model_name: str = "",
    ) -> str:
        """创建新会话，返回 session_id"""
        session_id = uuid.uuid4().hex[:12]
        meta = SessionMeta(
            session_id=session_id,
            title=title,
            model_name=model_name,
        )
        self._index[session_id] = meta
        self._save_index()
        logger.info("创建会话: %s (%s)", session_id, title)
        return session_id

    def list_sessions(self) -> list[SessionMeta]:
        """列出所有会话，按更新时间倒序"""
        sessions = sorted(
            self._index.values(),
            key=lambda m: m.updated_at,
            reverse=True,
        )
        return sessions

    def get_session_meta(self, session_id: str) -> Optional[SessionMeta]:
        """获取会话元数据"""
        return self._index.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        """删除会话（索引 + 数据文件）"""
        if session_id not in self._index:
            return False

        # 删除索引
        del self._index[session_id]
        self._save_index()

        # 删除数据文件
        data_path = self._dir / f"{session_id}.json"
        if data_path.exists():
            data_path.unlink()

        # 清理 last_session
        if self._get_last_session_id() == session_id:
            self._last_session_path.unlink(missing_ok=True)

        logger.info("删除会话: %s", session_id)
        return True

    # ======================== 记忆持久化 ========================

    def save_memory(self, session_id: str, memory: AgentMemory, model_name: str = "") -> None:
        """将会话记忆保存到 JSON 文件"""
        try:
            # 更新元数据
            if session_id in self._index:
                self._index[session_id].updated_at = datetime.now(timezone.utc).isoformat()
                self._index[session_id].message_count = memory.message_count
                if model_name:
                    self._index[session_id].model_name = model_name
                self._save_index()

            # 保存记忆数据
            data_path = self._dir / f"{session_id}.json"
            data = memory.to_dict()
            data_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # 记录最后活跃会话
            self._save_last_session_id(session_id)

            logger.debug("保存会话记忆: %s (%d 条消息)", session_id, memory.message_count)

        except Exception as e:
            logger.error("保存会话记忆失败 (%s): %s", session_id, e)

    def load_memory(
        self,
        session_id: str,
        llm: object = None,  # BaseChatModel，避免循环导入
    ) -> Optional[AgentMemory]:
        """从 JSON 文件恢复会话记忆"""
        data_path = self._dir / f"{session_id}.json"
        if not data_path.exists():
            logger.warning("会话数据文件不存在: %s", session_id)
            return None

        try:
            data = json.loads(data_path.read_text(encoding="utf-8"))
            memory = AgentMemory.from_dict(data, llm=llm)
            logger.info(
                "恢复会话记忆: %s (%d 条消息)",
                session_id,
                memory.message_count,
            )
            return memory
        except Exception as e:
            logger.error("恢复会话记忆失败 (%s): %s", session_id, e)
            return None

    # ======================== 上次会话 ========================

    def _save_last_session_id(self, session_id: str) -> None:
        """保存最后活跃的会话 ID"""
        try:
            self._last_session_path.write_text(session_id, encoding="utf-8")
        except Exception:
            pass

    def _get_last_session_id(self) -> Optional[str]:
        """获取上次活跃的会话 ID"""
        if self._last_session_path.exists():
            try:
                sid = self._last_session_path.read_text(encoding="utf-8").strip()
                if sid and sid in self._index:
                    return sid
            except Exception:
                pass
        return None

    def get_last_session_id(self) -> Optional[str]:
        """公开方法：获取上次会话 ID"""
        return self._get_last_session_id()

    # ======================== 统计 ========================

    def stats(self) -> dict:
        """返回存储统计信息"""
        total_messages = sum(m.message_count for m in self._index.values())
        total_size = 0
        for sid in self._index:
            path = self._dir / f"{sid}.json"
            if path.exists():
                total_size += path.stat().st_size

        return {
            "total_sessions": len(self._index),
            "total_messages": total_messages,
            "total_size_mb": round(total_size / 1024 / 1024, 2),
            "session_dir": str(self._dir),
        }
