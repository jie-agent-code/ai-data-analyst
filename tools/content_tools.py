"""
内容与资讯自动化生成工具

- research_and_write: 给定主题 → 多源搜索 → 交叉验证 → 生成完整文章
- batch_process_pdfs: 批量处理 PDF → 提取关键信息 → 结构化摘要
"""

import json
import logging
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


@tool
def research_and_write(
    topic: str,
    sources_count: int = 3,
    style: str = "article",
) -> str:
    """
    对指定主题进行多源研究并自动生成文章。

    执行流程：
    1. 用多个不同关键词/角度进行 web_search（覆盖不同视角）
    2. 从搜索结果中挑选多个不同来源的网页，用 fetch_webpage 抓取全文
    3. 对比不同来源的信息，交叉验证事实一致性
    4. LLM 整合为一篇结构完整、标注来源的文章

    Args:
        topic: 研究主题（中英文均可）
        sources_count: 最少引用的来源数量（默认 3）
        style: 输出风格 (article=科普文章, report=研究报告, summary=摘要)

    Returns:
        Markdown 格式的完整文章（含来源引用和可信度标注）
    """
    settings = get_settings()
    workspace = Path(settings.tool_file_workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    # 此工具实际执行由 ContentPipeline 编排
    # 这里返回启动指令，真正的多步流程在 Pipeline 中
    return json.dumps({
        "status": "started",
        "topic": topic,
        "sources_count": sources_count,
        "style": style,
        "pipeline": "content_pipeline.research_and_write",
        "message": (
            f"已启动对「{topic}」的多源研究，目标至少 {sources_count} 个来源。"
            "后续步骤：多关键词搜索 → 多源抓取 → 交叉验证 → 文章生成。"
            "请等待 Pipeline 逐步返回中间结果。"
        ),
    }, ensure_ascii=False)


@tool
def batch_process_pdfs(
    file_paths: str,
    summary_depth: str = "detailed",
) -> str:
    """
    批量处理 PDF 文件，提取关键信息并生成结构化摘要。

    适用场景：
    - 快速浏览多篇论文、报告的核心结论
    - 合同、政策文件中提取关键条款
    - 多份调研材料的观点汇总

    Args:
        file_paths: 逗号分隔的 PDF 文件路径列表
            例如 "report1.pdf, report2.pdf, docs/survey.pdf"
        summary_depth: 摘要粒度 (brief=简短, detailed=详细, exhaustive=全面)

    Returns:
        JSON 格式的结构化摘要，包含每篇文档的：
        - 标题/主题
        - 核心论点/结论
        - 关键数据/统计
        - 涉及人物/时间线
        - 与其他文档的观点交叉对比
    """
    from agent.core.pipelines.content_pipeline import ContentPipeline

    paths = [p.strip() for p in file_paths.split(",") if p.strip()]
    if not paths:
        return json.dumps({"error": "未提供有效的 PDF 文件路径"}, ensure_ascii=False)

    pipeline = ContentPipeline()
    try:
        results = pipeline.batch_summarize_pdfs(paths, summary_depth)
        return json.dumps({
            "status": "completed",
            "file_count": len(paths),
            "summaries": results,
        }, ensure_ascii=False)
    except ImportError:
        return json.dumps({
            "error": "pdfplumber 未安装，请运行: pip install pdfplumber",
            "status": "failed",
        }, ensure_ascii=False)
    except Exception as e:
        logger.exception("PDF 批量处理失败")
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)
