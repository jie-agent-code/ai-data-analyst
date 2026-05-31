"""
网络搜索工具

基于 DuckDuckGo 的无 API Key 实时网页搜索。
支持关键词搜索和结果内容抓取。
"""

import logging
from typing import Optional

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


@tool
def web_search(query: str, max_results: Optional[int] = None) -> str:
    """
    使用 DuckDuckGo 搜索互联网，获取实时信息。

    适用于：
    - 查找最新新闻、技术趋势、文档
    - 获取你不知道或不确定的事实信息
    - 搜索代码示例、解决方案
    - 查询实时数据（天气、股票等）

    搜索结果包含标题、URL 和摘要信息。

    Args:
        query: 搜索关键词（支持中英文）
        max_results: 最大返回结果数（默认使用配置值，通常为 5）

    Returns:
        搜索结果列表，包含标题、URL 和摘要
    """
    settings = get_settings()
    n = max_results or settings.tool_search_max_results
    n = min(n, 20)  # 上限保护

    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=n))

        if not results:
            return f"未找到与 '{query}' 相关的搜索结果。"

        lines = [f"🔍 搜索: {query}  (共 {len(results)} 条结果)\n"]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            href = r.get("href", "")
            body = r.get("body", "")
            # 截断过长的摘要
            if len(body) > 300:
                body = body[:300] + "..."

            lines.append(f"{i}. {title}")
            lines.append(f"   URL: {href}")
            lines.append(f"   {body}")
            lines.append("")

        return "\n".join(lines)

    except ImportError:
        return (
            "错误：未安装 duckduckgo-search 库。\n"
            "请运行: pip install duckduckgo-search"
        )
    except Exception:
        # duckduckgo_search 可能抛出 DuckDuckGoSearchException
        # 尝试旧版 API 兼容
        try:
            from duckduckgo_search import DDGS as DDGSOld
            with DDGSOld() as ddgs:
                results = list(ddgs.text(query, max_results=n))
            if results:
                lines = [f"🔍 搜索: {query}  (共 {len(results)} 条结果)\n"]
                for i, r in enumerate(results, 1):
                    title = r.get("title", "无标题")
                    href = r.get("href", "")
                    body = r.get("body", "")
                    if len(body) > 300:
                        body = body[:300] + "..."
                    lines.append(f"{i}. {title}")
                    lines.append(f"   URL: {href}")
                    lines.append(f"   {body}")
                    lines.append("")
                return "\n".join(lines)
        except Exception:
            pass

        logger.exception("搜索失败: %s", query)
        return f"搜索 '{query}' 时发生错误，可能是网络问题或 DuckDuckGo 限流。"


@tool
def fetch_webpage(url: str, max_length: int = 5000) -> str:
    """
    抓取指定网页的文本内容。

    用于获取搜索结果的详细内容，阅读文章、文档页面等。
    会提取页面的纯文本内容，过滤掉 HTML 标签和脚本。

    Args:
        url: 要抓取的网页 URL
        max_length: 返回内容的最大字符数（默认 5000）

    Returns:
        网页的文本内容
    """
    import httpx

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }

        with httpx.Client(timeout=15, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()

        html = response.text

        # 简单 HTML 转纯文本（不依赖 BeautifulSoup）
        import re

        # 移除 script 和 style 标签及其内容
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

        # 移除 HTML 标签
        text = re.sub(r"<[^>]+>", " ", html)

        # 清理空白
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"&lt;", "<", text)
        text = re.sub(r"&gt;", ">", text)
        text = re.sub(r"&quot;", '"', text)
        text = re.sub(r"&#?\w+;", " ", text)

        # 合并多个空白
        text = re.sub(r"\s+", " ", text).strip()

        # 截断
        if len(text) > max_length:
            text = text[:max_length] + f"\n\n... (内容已截断，共 {len(text)} 字符)"

        return f"📄 {url}\n\n{text}"

    except httpx.HTTPStatusError as e:
        return f"HTTP 错误：{e.response.status_code} - {url}"
    except httpx.RequestError as e:
        return f"请求错误：无法访问 {url} - {e}"
    except Exception as e:
        logger.exception("抓取网页失败: %s", e)
        return f"抓取网页时发生错误：{e}"
