"""
MCP (Model Context Protocol) 工具适配层

通过 langchain-mcp-adapters 将 MCP Server 暴露的工具自动转换为 LangChain BaseTool。
支持 stdio 和 SSE 两种传输方式，与本地 ALL_TOOLS 无缝合并。

使用方式:
    from agent.tools.mcp_tools import MCPToolLoader

    loader = MCPToolLoader.from_config()
    mcp_tools = await loader.load_tools()
    all_tools = ALL_TOOLS + mcp_tools

配置方式 (.env):
    # 单个 MCP Server (stdio)
    MCP_SERVERS_CONFIG='{"filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]}}'

    # 多个 MCP Server
    MCP_SERVERS_CONFIG='{"filesystem": {...}, "fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}}'
"""
import json
import logging
import os
from typing import Optional

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class MCPToolLoader:
    """MCP 工具加载器

    负责从配置文件读取 MCP Server 列表，
    通过 langchain-mcp-adapters 连接并加载工具。
    """

    def __init__(self, servers_config: dict | None = None):
        """
        Args:
            servers_config: MCP Server 配置字典，格式：
                {
                    "server_name": {
                        "command": "npx",
                        "args": ["-y", "package-name", "..."],
                        "env": {},                    # 可选
                    }
                }
        """
        self._servers_config = servers_config or {}
        self._client = None
        self._tools: list[BaseTool] = []

    @classmethod
    def from_config(cls) -> "MCPToolLoader":
        """从环境变量加载配置"""
        config_raw = os.getenv("MCP_SERVERS_CONFIG", "")
        if not config_raw:
            logger.info("未配置 MCP_SERVERS_CONFIG，跳过 MCP 工具加载")
            return cls(servers_config={})

        try:
            config = json.loads(config_raw)
            logger.info("加载 MCP 配置: %d 个 Server", len(config))
            return cls(servers_config=config)
        except json.JSONDecodeError as e:
            logger.error("MCP_SERVERS_CONFIG JSON 解析失败: %s", e)
            return cls(servers_config={})

    @property
    def is_configured(self) -> bool:
        """是否有 MCP Server 配置"""
        return bool(self._servers_config)

    async def load_tools(self) -> list[BaseTool]:
        """连接所有 MCP Server 并加载工具

        Returns:
            从所有 MCP Server 加载的 LangChain BaseTool 列表
        """
        if not self._servers_config:
            return []

        if self._tools:
            return self._tools

        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
        except ImportError:
            logger.warning(
                "未安装 langchain-mcp-adapters，跳过 MCP 工具加载。"
                "安装: pip install langchain-mcp-adapters"
            )
            return []

        try:
            self._client = MultiServerMCPClient(self._servers_config)
            tools = await self._client.get_tools()

            logger.info("MCP 工具加载完成: %d 个工具", len(tools))
            for t in tools:
                logger.debug("  - %s: %s", t.name, t.description)

            self._tools = list(tools)
            return self._tools

        except Exception as e:
            logger.error("MCP 工具加载失败: %s", e)
            return []

    async def close(self):
        """关闭所有 MCP 连接"""
        if self._client and hasattr(self._client, "close"):
            try:
                await self._client.close()
            except Exception:
                pass
        self._tools = []
        logger.info("MCP 连接已关闭")

    @staticmethod
    def print_available_servers() -> str:
        """列出常用的 MCP Server（仅供参考）"""
        examples = [
            ("文件系统", "npx -y @modelcontextprotocol/server-filesystem <目录>"),
            ("网页抓取", "uvx mcp-server-fetch"),
            ("Git 操作", "uvx mcp-server-git --repository <路径>"),
            ("SQLite", "uvx mcp-server-sqlite --db-path <数据库路径>"),
            ("Brave 搜索", "npx @anthropic/mcp-server-brave-search"),
            ("PostgreSQL", "npx @modelcontextprotocol/server-postgres"),
        ]
        lines = ["## 常用 MCP Server\n"]
        for name, cmd in examples:
            lines.append(f"- **{name}**: `{cmd}`")
        lines.append(
            "\n配置方式: 在 .env 中设置 MCP_SERVERS_CONFIG（JSON 格式）"
        )
        return "\n".join(lines)


async def load_mcp_tools() -> list[BaseTool]:
    """快捷函数：从配置加载 MCP 工具

    Returns:
        MCP 工具列表（可能为空）
    """
    loader = MCPToolLoader.from_config()
    if not loader.is_configured:
        return []
    return await loader.load_tools()
