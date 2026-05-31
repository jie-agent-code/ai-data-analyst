"""
探索式分析工具

suggest_deep_dive: 分析完成后主动发现异常模式，生成追问方向卡片。
"""

import json
import logging
from pathlib import Path

from langchain_core.tools import tool

from agent.config import get_settings

logger = logging.getLogger(__name__)


def _parse_json_input(raw_input: str) -> dict:
    """解析 JSON 字符串或文件路径"""
    try:
        data = json.loads(raw_input)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        p = Path(raw_input)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"error": "无法解析输入", "status": "failed"}


@tool
def suggest_deep_dive(analysis_result: str) -> str:
    """
    探索式分析：分析完成后自动发现数据中的异常模式和值得深入的方向。

    使用时机：
    - 在 analyze_tabular_data 完成后调用
    - 生成追问建议，引导用户选择深入分析方向
    - 每个发现卡片包含：异常标题、数据事实、追问问题、深入策略

    输出的发现卡片会以对话形式展示给用户，用户可以：
    - 说"第一个"选择某个方向
    - 说"退货率"聚焦特定指标
    - 说"全部深入"让 Agent 依次分析所有方向

    Args:
        analysis_result: analyze_tabular_data 返回的 JSON 字符串，或 JSON 文件路径

    Returns:
        JSON 格式的发现卡片列表，每张卡包含 title/sev/fact/question/strategy
    """
    result = _parse_json_input(analysis_result)
    if "error" in result:
        return json.dumps(result, ensure_ascii=False)

    try:
        from agent.core.pipelines.discovery_pipeline import DiscoveryPipeline

        pipeline = DiscoveryPipeline()
        cards = pipeline.discover(result)

        if not cards:
            return json.dumps({
                "status": "none",
                "message": "未发现明显异常模式，数据整体表现正常。",
                "hint": "你可以说「生成完整报告」直接出报告，或问具体问题。",
            }, ensure_ascii=False)

        output = {
            "status": "discovered",
            "count": len(cards),
            "cards": cards,
            "hint": "选择以下任一方向深入分析，或说「全部深入」依次分析。"
        }
        return json.dumps(output, ensure_ascii=False, default=str)

    except Exception as e:
        logger.exception("探索式分析失败")
        return json.dumps({"error": str(e), "status": "failed"}, ensure_ascii=False)
