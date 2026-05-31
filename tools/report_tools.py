"""
报告自动生成工具

连接 DataPipeline / ComparePipeline 的输出到 ReportPipeline，
实现"分析 → 报告"的自动桥接。

generate_report: 接收分析结果 JSON，自动编排为 PDF/Word 报告。
"""

import json
import logging
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


def _parse_analysis_result(raw_input: str) -> dict:
    """解析分析结果，支持 JSON 字符串和文件路径"""
    # 尝试直接解析 JSON
    try:
        data = json.loads(raw_input)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, TypeError):
        pass

    # 尝试作为文件路径读取
    try:
        p = Path(raw_input)
        if p.exists():
            raw_input = p.read_text(encoding="utf-8")
            data = json.loads(raw_input)
            if isinstance(data, dict):
                return data
    except Exception:
        pass

    # 无法解析
    return {"error": "无法解析分析结果，请传入 JSON 字符串或 JSON 文件路径"}


def _build_sections_from_data_analysis(result: dict) -> list[dict]:
    """从 DataPipeline.analyze() 结果构建报告章节"""
    sections = []

    # 概览
    shape = result.get("shape", {})
    columns = result.get("columns", [])
    overview_body = (
        f"数据文件: {result.get('file', '未知')}\n"
        f"数据规模: {shape.get('rows', '?')} 行 × {shape.get('columns', '?')} 列\n"
        f"字段列表: {', '.join(columns) if columns else '无'}"
    )
    sections.append({"heading": "数据概览", "body": overview_body})

    # 描述统计
    stats = result.get("statistics", {})
    if stats:
        stats_body_lines = []
        for col, info in stats.items():
            stats_body_lines.append(
                f"**{col}**: 均值={info.get('mean', 'N/A')}, "
                f"中位数={info.get('median', 'N/A')}, "
                f"标准差={info.get('std', 'N/A')}, "
                f"最小值={info.get('min', 'N/A')}, "
                f"最大值={info.get('max', 'N/A')}, "
                f"缺失值={info.get('missing', 0)}"
            )
        sections.append({"heading": "描述统计", "body": "\n".join(stats_body_lines)})

    # 异常值
    outliers = result.get("outliers", {})
    if outliers:
        out_body_lines = []
        for col, info in outliers.items():
            out_body_lines.append(
                f"**{col}**: 异常值 {info.get('count', 0)} 个 "
                f"({info.get('percentage', 0)}%), "
                f"正常范围 {info.get('range', 'N/A')}"
            )
        sections.append({"heading": "异常值检测", "body": "\n".join(out_body_lines)})

    # 相关性
    corrs = result.get("correlations", [])
    if corrs:
        corr_body_lines = []
        for pair in corrs:
            val = pair.get("correlation", 0)
            strength = "强" if abs(val) > 0.7 else "中等" if abs(val) > 0.4 else "弱"
            corr_body_lines.append(
                f"**{pair.get('col_a', '?')}** ↔ **{pair.get('col_b', '?')}**: "
                f"{val} ({strength}相关)"
            )
        sections.append({"heading": "相关性分析", "body": "\n".join(corr_body_lines)})

    return sections


def _build_sections_from_compare(result: dict) -> list[dict]:
    """从 ComparePipeline.compare() 结果构建报告章节"""
    sections = []

    overview_body = (
        f"文件 A: {result.get('file_a', '未知')}\n"
        f"文件 B: {result.get('file_b', '未知')}\n"
        f"共同列: {', '.join(result.get('common_columns', [])) or '无'}"
    )
    sections.append({"heading": "对比概览", "body": overview_body})

    # 差异列
    diffs = result.get("differences", {})
    if diffs:
        diff_body_lines = []
        for col, info in diffs.items():
            diff_body_lines.append(
                f"**{col}**: 变化 {info.get('change_pct', 'N/A')}% "
                f"(从 {info.get('value_a', 'N/A')} → {info.get('value_b', 'N/A')})"
            )
        sections.append({"heading": "关键差异", "body": "\n".join(diff_body_lines)})

    # 高亮变化 >10%
    highlights = result.get("highlights", [])
    if highlights:
        hl_body = "\n".join(
            f"- **{h.get('column', '?')}**: {h.get('change_pct', '?')}% ({h.get('detail', '')})"
            for h in highlights
        )
        sections.append({"heading": "显著变化 (>10%)", "body": hl_body})

    return sections


@tool
def generate_report(
    analysis_result: str,
    report_type: str = "pdf",
    title: Optional[str] = None,
    focus_areas: Optional[str] = None,
) -> str:
    """
    根据数据分析结果自动生成专业 PDF 或 Word 报告。

    支持的分析结果来源：
    - analyze_tabular_data 的输出（CSV/Excel 数据分析）
    - compare_files 的输出（文件对比分析）
    - 手动编写的 JSON 结构

    生成的报告包含：
    - 封面（标题 + 时间戳）
    - AI 洞察：LLM 对数据的自然语言解读（趋势、风险、建议）
    - 数据概览、描述统计、异常值检测、相关性分析等章节
    - 嵌入的分析图表

    迭代工作流：建议先使用 preview_report_outline 预览大纲，根据用户反馈指定 focus_areas 重新生成。

    Args:
        analysis_result: 分析结果的 JSON 字符串，或 JSON 文件路径
        report_type: 报告格式 (pdf / docx)
        title: 报告标题，为空则自动生成
        focus_areas: [可选] 需要重点深化的章节，逗号分隔。如 "描述统计,异常值检测"。留空则完整生成所有章节

    Returns:
        报告文件路径和摘要信息
    """
    from agent.core.pipelines.report_orchestrator import ReportOrchestrator

    settings = get_settings()
    result = _parse_analysis_result(analysis_result)

    if "error" in result:
        return json.dumps(result, ensure_ascii=False)

    # 使用 ReportOrchestrator 编排（自动集成 AI 洞察）
    orchestrator = ReportOrchestrator()
    try:
        report_info = orchestrator.orchestrate(
            analysis_result=result,
            format=report_type,
            title=title,
            use_ai_insights=True,
        )

        # focus_areas 定向深化：标注重点章节
        if focus_areas:
            areas = [a.strip() for a in focus_areas.split(",")]
            report_info["focus_areas"] = areas
            report_info["hint"] = f"已针对以下章节生成深度洞察: {', '.join(areas)}"

        summary = {
            "status": report_info.get("status", "completed"),
            "report_path": report_info.get("report_path", ""),
            "title": report_info.get("title", ""),
            "sections_count": report_info.get("sections_count", 0),
            "charts_embedded": report_info.get("charts_embedded", 0),
            "ai_insights": report_info.get("ai_insights", False),
        }
        if focus_areas:
            summary["focus_areas"] = areas
        return json.dumps(summary, ensure_ascii=False, default=str)
    except ImportError as e:
        return json.dumps({
            "error": f"缺少必要依赖: {e}",
            "hint": "PDF 需要: pip install reportlab; Word 需要: pip install python-docx",
        }, ensure_ascii=False)
    except Exception as e:
        logger.exception("报告生成失败")
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)


@tool
def preview_report_outline(analysis_result: str) -> str:
    """
    预览报告大纲：分析完成后先展示结构化大纲，供用户确认后再生成完整报告。

    典型的迭代工作流：
    1. 调用 analyze_tabular_data 分析数据
    2. 调用 preview_report_outline 生成并展示大纲
    3. 等待用户反馈（如"重点看异常值"）
    4. 根据反馈调用 generate_report(focus_areas="异常值检测") 生成定向深化报告

    Args:
        analysis_result: 分析结果的 JSON 字符串，或 JSON 文件路径（与 generate_report 相同）

    Returns:
        结构化报告大纲，包含各章节标题和简短摘要，以及可用图表的列表
    """
    result = _parse_analysis_result(analysis_result)
    if "error" in result:
        return json.dumps(result, ensure_ascii=False)

    outline_lines = ["## 📋 报告大纲预览\n"]

    # 确定报告类型
    if "differences" in result or "highlights" in result:
        outline_lines.append("**报告类型**: 数据对比报告\n")
        outline_lines.append("### 章节结构\n")
        outline_lines.append("1. **对比概览** — 两份数据的规模、字段、共同列概要")
        outline_lines.append("2. **关键差异** — 各列变化的百分比和方向")
        highlights = result.get("highlights", [])
        if highlights:
            outline_lines.append("3. **显著变化 (>10%)** — 重点关注的高亮变化指标")
    elif "statistics" in result or "columns" in result:
        outline_lines.append("**报告类型**: 数据分析报告\n")
        outline_lines.append("### 章节结构\n")
        outline_lines.append("1. **数据概览** — 数据规模、字段构成、数据质量判断")
        outline_lines.append("2. **描述统计** — 各指标的均值、分布、极值解读")
        if result.get("outliers"):
            outline_lines.append("3. **异常值检测** — 异常数据的风险评估和原因推测")
        if result.get("correlations"):
            outline_lines.append("4. **相关性分析** — 相关列之间的业务联系解读")
        outline_lines.append("5. **综合建议** — 基于分析结果的行动建议")
    else:
        outline_lines.append("**报告类型**: 通用分析报告\n")
        outline_lines.append("1. **分析结果** — 原始数据概览")

    # 可用图表
    charts = result.get("charts", [])
    if charts:
        outline_lines.append(f"\n### 📊 可用图表 ({len(charts)} 张)\n")
        for i, c in enumerate(charts, 1):
            name = Path(str(c)).stem
            outline_lines.append(f"{i}. {name}")

    # 用户操作指引
    outline_lines.append("\n---\n")
    outline_lines.append("**下一步**: 请确认大纲，或告诉我需要重点分析的章节。\n")
    outline_lines.append("- 说「重点看 XXX」我会在对应章节生成深度洞察\n")
    outline_lines.append("- 说「生成完整报告」或直接确认，我将生成 PDF 报告")

    return "\n".join(outline_lines)
