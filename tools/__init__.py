"""工具层 - 文件操作、网络搜索、代码执行、MCP 协议"""

import logging
from typing import Optional

from langchain_core.tools import BaseTool

from agent.tools.file_tools import list_directory, read_file, write_file
from agent.tools.search_tools import fetch_webpage, web_search
from agent.tools.code_tools import execute_python
from agent.tools.mcp_tools import MCPToolLoader, load_mcp_tools
from agent.tools.time_tools import get_current_time
from agent.tools.chart_tools import create_bar_chart, create_pie_chart, create_line_chart
from agent.tools.content_tools import research_and_write, batch_process_pdfs
from agent.tools.data_tools import analyze_tabular_data
from agent.tools.compare_tools import compare_files
from agent.tools.report_tools import generate_report, preview_report_outline
from agent.tools.smart_chart_tools import create_smart_chart
from agent.tools.discovery_tools import suggest_deep_dive
from agent.tools.workspace_tools import scan_workspace

logger = logging.getLogger(__name__)

ALL_TOOLS: list[BaseTool] = [
    read_file,
    write_file,
    list_directory,
    web_search,
    fetch_webpage,
    execute_python,
    get_current_time,
    create_bar_chart,
    create_pie_chart,
    create_line_chart,
    create_smart_chart,
    research_and_write,
    batch_process_pdfs,
    analyze_tabular_data,
    compare_files,
    generate_report,
    preview_report_outline,
    suggest_deep_dive,
    scan_workspace,
]

# 全局 MCP 工具缓存
_mcp_tools: list[BaseTool] = []
_mcp_loader: Optional[MCPToolLoader] = None

__all__ = [
    "ALL_TOOLS",
    "read_file",
    "write_file",
    "list_directory",
    "web_search",
    "fetch_webpage",
    "execute_python",
    "get_current_time",
    "create_bar_chart",
    "create_pie_chart",
    "create_line_chart",
    "create_smart_chart",
    "research_and_write",
    "batch_process_pdfs",
    "analyze_tabular_data",
    "compare_files",
    "generate_report",
    "preview_report_outline",
    "suggest_deep_dive",
    "scan_workspace",
    "MCPToolLoader",
    "load_mcp_tools",
    "get_all_tools",
    "reload_mcp_tools",
]


async def reload_mcp_tools() -> list[BaseTool]:
    """重新加载 MCP 工具（可在运行时调用刷新）"""
    global _mcp_tools, _mcp_loader

    if _mcp_loader:
        await _mcp_loader.close()

    _mcp_loader = MCPToolLoader.from_config()
    _mcp_tools = await _mcp_loader.load_tools()
    logger.info("MCP 工具重载: %d 个", len(_mcp_tools))
    return _mcp_tools


def get_all_tools() -> list[BaseTool]:
    """获取所有可用工具（本地 + MCP）

    Returns:
        本地工具和 MCP 工具的合并列表
    """
    combined = list(ALL_TOOLS)
    combined.extend(_mcp_tools)
    return combined
