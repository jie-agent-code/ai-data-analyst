"""
本地化数据结构化分析与处理

analyze_tabular_data: CSV/Excel 文件上传 → 自动分析
"""

import json
import logging
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


@tool
def analyze_tabular_data(
    file_path: str,
    analysis_type: str = "full",
    auto_report: bool = False,
) -> str:
    """
    分析 CSV 或 Excel 文件，自动输出统计报告和图表。

    执行流程：
    1. 加载文件（自动检测 CSV / Excel）
    2. 基础描述统计（均值、中位数、标准差、分布）
    3. 数值列相关性分析
    4. 时间列趋势检测
    5. 异常值识别（IQR 方法）
    6. 自动生成图表（柱状图/折线图）
    7. [可选] 自动生成 PDF/Word 报告

    Args:
        file_path: CSV 或 Excel 文件路径（在 workspace 内）
        analysis_type: 分析类型 (full=完整分析, basic=基础统计, outliers=异常检测)
        auto_report: 是否自动生成 PDF 报告 (默认 False)

    Returns:
        结构化分析报告（含统计结果表格和图表文件路径）
    """
    from agent.core.pipelines.data_pipeline import DataPipeline

    settings = get_settings()
    workspace = Path(settings.tool_file_workspace)
    file_full = workspace / file_path if not Path(file_path).is_absolute() else Path(file_path)

    if not file_full.exists():
        return json.dumps({
            "error": f"文件不存在: {file_path}",
            "hint": "请先将文件放到 workspace 目录下",
        }, ensure_ascii=False)

    pipeline = DataPipeline()
    try:
        result = pipeline.analyze(str(file_full), analysis_type)

        # 自动发现异常模式（注入到返回结果，Agent 可直接展示）
        try:
            from agent.core.pipelines.discovery_pipeline import DiscoveryPipeline
            dp = DiscoveryPipeline()
            discoveries = dp.discover(result)
            if discoveries:
                result["discoveries"] = discoveries
                result["_display_hint"] = (
                    "以下是数据中发现的问题，用 emoji 标记严重度展示给用户："
                    "🔴=高 🟡=中 🟢=低。每个问题附带一个自然的追问。"
                )
        except Exception as e:
            logger.warning("自动发现失败（非致命）: %s", e)

        # 自动生成报告
        report_info = None
        if auto_report:
            try:
                from agent.core.pipelines.report_orchestrator import ReportOrchestrator
                orchestrator = ReportOrchestrator()
                report_info = orchestrator.orchestrate(
                    analysis_result=result,
                    format="pdf",
                )
                result["auto_report"] = report_info
            except ImportError as e:
                result["auto_report_warning"] = f"自动报告生成失败（缺少依赖）: {e}"
            except Exception as e:
                logger.exception("自动报告生成出错")
                result["auto_report_warning"] = f"自动报告生成失败: {e}"

        return json.dumps(result, ensure_ascii=False, default=str)
    except ImportError as e:
        return json.dumps({
            "error": f"缺少必要依赖: {e}",
            "hint": "请运行: pip install pandas openpyxl",
        }, ensure_ascii=False)
    except Exception as e:
        logger.exception("数据分析失败: %s", file_path)
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)
