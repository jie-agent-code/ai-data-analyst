"""
数据对比工具

compare_files: 上传两份文件 → 自动提取 → 对比差异 → 生成报告
"""

import json
import logging
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


@tool
def compare_files(
    file_a: str,
    file_b: str,
    threshold: float = 10.0,
    output_format: str = "markdown",
) -> str:
    """
    对比两份文件（CSV/Excel/PDF/Word），自动识别并逐项对比差异。

    执行流程：
    1. 自动识别文件格式（CSV/Excel/PDF/Word）
    2. 提取结构化数据（表格 → DataFrame）
    3. 列名智能对齐（模糊匹配相似列名）
    4. 逐列计算差异：均值变化、总和变化、变化百分比
    5. 标记超过阈值的异常变化（默认 10%）
    6. 生成对比图表和结构化报告

    适用场景：
    - 月度/季度数据变化对比
    - 前后两份报表差异追踪
    - PDF/Word 文档中的数据提取与对比

    Args:
        file_a: 文件A路径（基准文件，如 "workspace/5月数据.csv"）
        file_b: 文件B路径（对比文件，如 "workspace/6月数据.csv"）
        threshold: 变化阈值（%），超过此值高亮标注，默认 10.0
        output_format: 输出格式 (markdown/json)，默认 markdown

    Returns:
        结构化对比报告：
        - 高亮所有变化 >threshold% 的指标（🔴 上涨 / 🟢 下跌）
        - 对比图表路径
        - 列名对齐记录
    """
    from agent.core.pipelines.compare_pipeline import ComparePipeline

    settings = get_settings()
    workspace = Path(settings.tool_file_workspace)

    # 路径处理
    path_a = Path(file_a)
    path_b = Path(file_b)

    if not path_a.is_absolute():
        path_a = workspace / file_a
    if not path_b.is_absolute():
        path_b = workspace / file_b

    if not path_a.exists():
        return json.dumps({
            "error": f"文件A不存在: {file_a}",
            "hint": "请确保文件在 workspace 目录下",
        }, ensure_ascii=False)
    if not path_b.exists():
        return json.dumps({
            "error": f"文件B不存在: {file_b}",
            "hint": "请确保文件在 workspace 目录下",
        }, ensure_ascii=False)

    pipeline = ComparePipeline()
    try:
        result = pipeline.compare(str(path_a), str(path_b), threshold)

        if output_format == "markdown":
            return _format_as_markdown(result)
        else:
            return json.dumps(result, ensure_ascii=False, default=str, indent=2)

    except ImportError as e:
        return json.dumps({"error": f"缺少依赖: {e}", "hint": str(e)}, ensure_ascii=False)
    except Exception as e:
        logger.exception("对比失败: %s vs %s", file_a, file_b)
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)


def _format_as_markdown(result: dict) -> str:
    """将对比结果格式化为 Markdown"""
    lines = [
        f"# 📊 数据对比报告",
        f"",
        f"**文件A**: `{Path(result['file_a']).name}` ({result['shape_a']['rows']}行 × {result['shape_a']['cols']}列)",
        f"**文件B**: `{Path(result['file_b']).name}` ({result['shape_b']['rows']}行 × {result['shape_b']['cols']}列)",
        f"**阈值**: 变化 ≥{10}% 自动高亮",
        f"",
    ]

    # 对齐信息
    alignment = result.get("alignment", {})
    if alignment.get("only_in_a") or alignment.get("only_in_b"):
        lines.append("### 🔗 列名对齐")
        if alignment.get("matched"):
            for m in alignment["matched"]:
                if "≈" in str(m):
                    lines.append(f"- ✅ {m}")
        if alignment.get("only_in_a"):
            lines.append(f"- ⚠️ 仅在A中: {', '.join(alignment['only_in_a'])}")
        if alignment.get("only_in_b"):
            lines.append(f"- ⚠️ 仅在B中: {', '.join(alignment['only_in_b'])}")
        lines.append("")

    # 差异详情
    diffs = result.get("differences", [])
    if diffs:
        hl = [d for d in diffs if d.get("highlight")]
        normal = [d for d in diffs if not d.get("highlight")]

        lines.append(f"### 📈 变化明细（{len(hl)} 项显著 / {len(diffs)} 项总计）")
        lines.append("")

        if hl:
            lines.append("#### ⚠️ 显著变化（超过阈值）")
            lines.append("")
            lines.append("| 指标 | 文件A均值 | 文件B均值 | 变化% | 趋势 |")
            lines.append("|:-----|:---------|:---------|:------|:-----|")
            for d in hl:
                lines.append(
                    f"| {d.get('column', '')} | {d.get('mean_a', '-')} | "
                    f"{d.get('mean_b', '-')} | {d.get('change_pct', 0):+.1f}% | "
                    f"{d.get('direction', '')} |"
                )

        if normal and len(normal) <= 10:
            lines.append("")
            lines.append("#### → 正常波动（未超过阈值）")
            lines.append("")
            lines.append("| 指标 | 变化% |")
            lines.append("|:-----|:------|")
            for d in normal:
                note = d.get("note") or f"{d.get('change_pct', 0):+.1f}%"
                lines.append(f"| {d.get('column', '')} | {note} |")

    # 图表
    charts = result.get("charts", [])
    if charts:
        lines.append("")
        lines.append("### 📊 对比图表")
        for c in charts:
            lines.append(f"- 图表: `{c}`")

    return "\n".join(lines)
