"""
对话历史管理器

将每次对话持久化到 history/ 目录，按会话组织。
支持历史记录查看、搜索、回放。
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class HistoryEntry(BaseModel):
    """单条对话记录"""
    role: str  # "user" | "assistant"
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ConversationHistory(BaseModel):
    """一次完整对话"""
    session_id: str
    title: str = "未命名对话"
    messages: list[HistoryEntry] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    model_name: str = ""


class HistoryManager:
    """历史记录管理器

    目录结构：
        history/
        ├── index.json            # 所有对话的索引
        ├── {session_id}.json     # 单次对话详细内容
    """

    def __init__(self, history_dir: str = "./history"):
        self._dir = Path(history_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "index.json"
        self._index: dict[str, dict] = {}
        self._load_index()

    # ==================== 索引管理 ====================

    def _load_index(self):
        if self._index_path.exists():
            try:
                data = json.loads(self._index_path.read_text(encoding="utf-8"))
                self._index = data
            except Exception:
                self._index = {}

    def _save_index(self):
        try:
            self._index_path.write_text(
                json.dumps(self._index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.error("保存历史索引失败: %s", e)

    # ==================== 记录管理 ====================

    def add_entry(self, session_id: str, role: str, content: str) -> None:
        """添加一条对话记录"""
        entry = HistoryEntry(role=role, content=content)
        now = datetime.now().isoformat()

        # 更新索引
        if session_id not in self._index:
            # 第一次记录，用前 30 个字做标题
            title = content[:30].replace("\n", " ") + ("..." if len(content) > 30 else "")
            self._index[session_id] = {
                "title": title,
                "message_count": 0,
                "created_at": now,
                "updated_at": now,
            }
        else:
            self._index[session_id]["message_count"] += 1
            self._index[session_id]["updated_at"] = now

        self._save_index()

        # 追加到会话文件
        file_path = self._dir / f"{session_id}.json"
        if file_path.exists():
            data = json.loads(file_path.read_text(encoding="utf-8"))
        else:
            data = {"session_id": session_id, "messages": [], "created_at": now}
        data["messages"].append(entry.model_dump())
        data["updated_at"] = now
        file_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_conversations(self) -> list[ConversationHistory]:
        """列出所有历史对话"""
        result = []
        for sid, meta in sorted(
            self._index.items(),
            key=lambda x: x[1].get("updated_at", ""),
            reverse=True,
        ):
            conv = self.load_conversation(sid)
            if conv:
                result.append(conv)
            else:
                # 索引存在但文件丢失，从索引构建
                result.append(ConversationHistory(
                    session_id=sid,
                    title=meta.get("title", "未知"),
                    created_at=meta.get("created_at", ""),
                    updated_at=meta.get("updated_at", ""),
                ))
        return result

    def load_conversation(self, session_id: str) -> Optional[ConversationHistory]:
        """加载单次对话"""
        file_path = self._dir / f"{session_id}.json"
        if not file_path.exists():
            return None
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
            messages = [HistoryEntry(**m) for m in data.get("messages", [])]
            return ConversationHistory(
                session_id=session_id,
                title=self._index.get(session_id, {}).get("title", "无标题"),
                messages=messages,
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
            )
        except Exception as e:
            logger.error("加载历史失败 (%s): %s", session_id, e)
            return None

    def get_formatted_preview(self, session_id: str, max_msgs: int = 50) -> str:
        """获取对话的格式化文本（用于重新加载到 Agent 上下文）"""
        conv = self.load_conversation(session_id)
        if not conv:
            return f"未找到会话: {session_id}"
        lines = [f"## 历史对话: {conv.title}\n"]
        for m in conv.messages[-max_msgs:]:
            role = "👤 用户" if m.role == "user" else "🤖 助手"
            lines.append(f"**{role}** ({m.timestamp[:19]}):\n{m.content}\n")
        return "\n".join(lines)

    def delete_conversation(self, session_id: str) -> bool:
        """删除一次对话"""
        file_path = self._dir / f"{session_id}.json"
        deleted = False
        if file_path.exists():
            file_path.unlink()
            deleted = True
        if session_id in self._index:
            del self._index[session_id]
            self._save_index()
            deleted = True
        return deleted

    def set_title(self, session_id: str, title: str) -> None:
        """修改对话标题"""
        if session_id in self._index:
            self._index[session_id]["title"] = title
            self._save_index()


# 全局单例
_history_manager: Optional[HistoryManager] = None


def get_history_manager(history_dir: str = "./history") -> HistoryManager:
    global _history_manager
    if _history_manager is None:
        _history_manager = HistoryManager(history_dir)
    return _history_manager
